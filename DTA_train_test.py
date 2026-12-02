"""
Main：
1.  ESM-2 3B  (2560)
2.  CosineAnnealingWarmRestarts 
3.  MSELoss 
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import random_split
from torch_geometric.loader import DataLoader
import numpy as np
import sys
from datetime import datetime
import time

from utils import TestbedDataset, rmse, mse, pearson, ci
from BDEGNN import EnhancedGATNet


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True

def train_epoch(model, device, train_loader, optimizer, loss_fn, config):
    model.train()
    total_loss = 0
    valid_batches = 0

    for batch_idx, data in enumerate(train_loader):
        data = data.to(device)
        optimizer.zero_grad()

        output = model(data)
        
        loss = loss_fn(output, data.y.view(-1, 1).float())

        loss.backward()
        
        # clip_grad
        torch.nn.utils.clip_grad_norm_(model.parameters(), config['clip_grad'])
        
        optimizer.step()

        total_loss += loss.item() * len(data.y)
        valid_batches += len(data.y)

    return total_loss / valid_batches

def predict(model, device, loader):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            output = model(data)
            all_preds.extend(output.cpu().numpy().flatten())
            all_labels.extend(data.y.cpu().numpy().flatten())

    return np.asarray(all_labels), np.asarray(all_preds)


def evaluate(model, device, loader):
    all_labels, all_preds = predict(model, device, loader)
    labels_vary = np.unique(all_labels).size > 1
    return {
        'mse': mse(all_labels, all_preds),
        'rmse': rmse(all_labels, all_preds),
        'pearson': pearson(all_labels, all_preds) if labels_vary and np.unique(all_preds).size > 1 else float('nan'),
        'ci': ci(all_labels, all_preds) if labels_vary else float('nan')
    }

def main():
    SEED = 42
    setup_seed(SEED)
    
    dataset_name = sys.argv[1] if len(sys.argv) > 1 else 'davis'


    #  2560 (3B) 
    esm_dim = 1280 
    if os.path.exists(f'data/esm2_features_{dataset_name}_2560.pkl'):
        print(f"2560 (3B) features！")
        esm_dim = 2560
    elif os.path.exists(f'data/esm2_features_{dataset_name}_5120.pkl'):
        print(f" 5120 (15B) ！")
        esm_dim = 5120
    else:
        print(f"1280(650M) ")

    config = {
        'dataset': dataset_name,
        'lr': 1e-4, 
        'batch_size': 512, 
        'num_epochs': 300,
        'patience': 100,
        'val_fraction': 0.10,
        'clip_grad': 1.0,
        'esm_dim': esm_dim, 
        'output_dim': 512,
        'dropout': 0.1
    }

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output_dir = f'DTAoutputs/{dataset_name}_MSE_{timestamp}'
    os.makedirs(output_dir, exist_ok=False)
    checkpoint_path = os.path.join(output_dir, 'best_model.pt')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device} | ESM Dim: {esm_dim} | Loss: MSE")


    full_train = TestbedDataset(root='data', dataset=dataset_name + '_train', use_precomputed_esm2=True)
    if len(full_train) < 2:
        raise ValueError("At least two training samples are required for a validation split.")
    val_size = max(1, int(len(full_train) * config['val_fraction']))
    train_dataset, val_dataset = random_split(
        full_train, [len(full_train) - val_size, val_size],
        generator=torch.Generator().manual_seed(SEED)
    )
    print(f"Train: {len(train_dataset)} | Validation: {len(val_dataset)} | Split seed: {SEED}")

    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=4)

    # ==================== Model ====================
    model = EnhancedGATNet(
        output_dim=config['output_dim'],
        dropout=config['dropout'],
        esm_dim=config['esm_dim'] 
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=1e-4)

    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=15, T_mult=2, eta_min=1e-6
    )

    loss_fn = nn.MSELoss()


    best_val_mse = float('inf')
    best_epoch = None
    patience_count = 0

    print("Train...")
    for epoch in range(1, config['num_epochs'] + 1):
        start = time.time()
        
        train_loss = train_epoch(model, device, train_loader, optimizer, loss_fn, config)
        val_labels, val_preds = predict(model, device, val_loader)
        val_mse = mse(val_labels, val_preds)
        

        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"Epoch {epoch:03d} ({time.time()-start:.1f}s) | LR: {current_lr:.2e} | "
              f"Train loss: {train_loss:.4f} | Val MSE: {val_mse:.4f}")

        if np.isfinite(val_mse) and val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            patience_count = 0
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  Saved best checkpoint: Val MSE {best_val_mse:.4f}")
        else:
            patience_count += 1
            if patience_count >= config['patience']:
                print("Early Stopping.")
                break

    if best_epoch is None:
        raise RuntimeError("Validation MSE was never finite. No checkpoint was saved.")

    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    print(f"Best epoch: {best_epoch} | Val MSE: {best_val_mse:.4f} | Checkpoint: {checkpoint_path}")
    test_dataset = TestbedDataset(root='data', dataset=dataset_name + '_test', use_precomputed_esm2=True)
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=4)
    metrics = evaluate(model, device, test_loader)
    print(f"Test MSE: {metrics['mse']:.4f} | RMSE: {metrics['rmse']:.4f} | "
          f"Pearson: {metrics['pearson']:.4f} | CI: {metrics['ci']:.4f}")

if __name__ == "__main__":
    main()
