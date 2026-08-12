"""
train.py
Train the ToxSDG model (R-GAT with Jumping-Knowledge, ESM2-3B features).

Pipeline:
    1. Load heterogeneous peptide graphs (data/processed/train_graph.bin)
    2. Stratified split: 90% train / 10% validation
    3. Train with BCEWithLogitsLoss, AdamW, ReduceLROnPlateau
    4. Save the best checkpoint (by validation MCC) to
       output_model/<run>/best_model.pth

Model definitions are shared with predict.py via code/model.py.
"""

import os
import csv
import time
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import dgl
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import (f1_score, matthews_corrcoef, accuracy_score,
                             confusion_matrix, roc_auc_score,
                             average_precision_score)
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
from tqdm import tqdm

# Shared model definitions (code/model.py)
from model import RGATModel  # noqa: E402

# ---------------------------------------------------------------------------
# Paths (relative to the repository root, independent of the working directory)
# ---------------------------------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_CSV = os.path.join(REPO_ROOT, 'data', 'raw', 'train_sequence.csv')
EMBEDDING_DIR = os.path.join(REPO_ROOT, 'data', 'processed', 'train_embeddings')
GRAPH_FILE = os.path.join(REPO_ROOT, 'data', 'processed', 'train_graph.bin')


class GraphDataset(torch.utils.data.Dataset):
    """Heterogeneous graph dataset (distance + correlation edges)."""

    def __init__(self, dir_path, indexes=None):
        super().__init__()
        self.dir_path = dir_path
        self.graphs, _ = dgl.load_graphs(GRAPH_FILE)
        self.df = pd.read_csv(TRAIN_CSV, index_col=0)
        self.uni_to_index = {uni: idx for idx, uni in enumerate(self.df['sequence'])}
        self.indexes = self.df.index if indexes is None else indexes

    def __getitem__(self, i):
        idx = self.indexes[i]
        row = self.df.loc[idx]
        graph_index = self.uni_to_index[row['sequence']]
        graph = self.graphs[graph_index].clone()
        feat = np.load(os.path.join(self.dir_path, row.sequence + '.npz'))
        graph.nodes['residue'].data['wildtype_seq'] = torch.from_numpy(feat['wildtype_seq'])
        return graph, row['label'], idx

    def __len__(self):
        return len(self.indexes)


def hetero_collate_fn(batch):
    """Collate function for batching heterogeneous graphs."""
    graphs, labels, indices = zip(*batch)
    return dgl.batch(graphs), torch.tensor(labels, dtype=torch.float32), list(indices)


def calc_metrics(y_pred, y_true):
    y_pred_labels = (y_pred > 0.5).long()
    accuracy = accuracy_score(y_true, y_pred_labels)
    f1 = f1_score(y_true, y_pred_labels)
    mcc = matthews_corrcoef(y_true, y_pred_labels)
    return accuracy, f1, mcc


def run():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    seed = 3407
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    dgl.seed(seed)

    # Read labels and perform stratified 90/10 split
    df = pd.read_csv(TRAIN_CSV, index_col=0)
    labels = df['label'].values
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=seed)
    train_idx, val_idx = next(sss.split(df, labels))
    train_indexes = df.iloc[train_idx].index
    val_indexes = df.iloc[val_idx].index

    print(f"Total: {len(df)} | Train: {len(train_indexes)} | Val: {len(val_indexes)}")
    print(f"Train pos/neg: {labels[train_idx].sum()}/{len(train_idx)-labels[train_idx].sum()}")
    print(f"Val   pos/neg: {labels[val_idx].sum()}/{len(val_idx)-labels[val_idx].sum()}")

    # Hyper-parameters (as in the ToxSDG paper / original experiments)
    hidden_dim = 128
    num_rgat_layers = 4
    num_heads = 4
    epochs = 200
    batch_size = 256
    lr = 5e-5
    weight_decay = 1e-1
    patience = 50
    best_mcc = 0
    min_not_update_count = 0

    model_output_dir = os.path.join(REPO_ROOT, 'output_model')
    os.makedirs(model_output_dir, exist_ok=True)

    initial_time = time.strftime("%Y%m%d-%H%M%S")
    filename = f"{model_output_dir}/training_log_{initial_time}.csv"
    writer_log = SummaryWriter(f'{model_output_dir}/tb_logs')

    with open(filename, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Epoch', 'AUROC', 'AUPRC', 'Accuracy', 'F1', 'MCC',
                         'Train Loss', 'Val Loss', 'SN', 'SP', 'FDR'])

    criterion = nn.BCEWithLogitsLoss(reduction='mean')

    train_dataset = GraphDataset(EMBEDDING_DIR, train_indexes)
    train_dataloader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        drop_last=True, num_workers=0, collate_fn=hetero_collate_fn
    )
    val_dataset = GraphDataset(EMBEDDING_DIR, val_indexes)
    val_dataloader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        drop_last=False, num_workers=0, collate_fn=hetero_collate_fn
    )

    # Infer feature dimension from the first graph
    graph, _, _ = train_dataset[0]
    feature_dim = graph.nodes['residue'].data['wildtype_seq'].shape[-1]
    print(f"Feature dim: {feature_dim}")

    model = RGATModel(
        in_dim=feature_dim,
        hidden_dim=hidden_dim,
        num_rgat_layers=num_rgat_layers,
        num_heads=num_heads,
        feat_drop=0.05,
        attn_drop=0.05,
        dropout_rate=0.5
    ).to(device)

    print(f"RGAT-JK: {num_rgat_layers} conv layers, hidden={hidden_dim}, heads={num_heads}")
    print(f"JK output dim: {model.rgat.out_dim} (= {hidden_dim} * {1 + num_rgat_layers})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-6
    )
    st = time.time()

    train_loss_history = []
    val_loss_history = []

    print("Start full training...")
    for epoch in range(epochs):
        # --- Training ---
        model.train()
        total_train_loss = 0
        count = 0
        for graph, label, _ in tqdm(train_dataloader, leave=True, desc=f"Epoch {epoch+1} train"):
            graph = graph.to(device)
            label = label.float().to(device)
            wildtype_seq = graph.nodes['residue'].data['wildtype_seq']
            logits = model(graph, wildtype_seq).squeeze(1)

            loss = criterion(logits, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            count += label.size(0)
            total_train_loss += loss.item() * label.size(0)

        avg_train_loss = total_train_loss / count
        train_loss_history.append(avg_train_loss)

        # --- Validation ---
        model.eval()
        y_pred, y_true = [], []
        total_val_loss = 0
        val_count = 0
        with torch.no_grad():
            for graph, labels, _ in tqdm(val_dataloader, leave=True, desc=f"Epoch {epoch+1} val"):
                graph = graph.to(device)
                labels = labels.float().to(device)
                wildtype_seq = graph.nodes['residue'].data['wildtype_seq']
                logits = model(graph, wildtype_seq).squeeze(1)
                loss = criterion(logits, labels)

                # Manual sigmoid: convert logits to probabilities
                pred_probs = torch.sigmoid(logits)

                val_count += labels.size(0)
                total_val_loss += loss.item() * labels.size(0)
                y_pred.extend(pred_probs.cpu().numpy())
                y_true.extend(labels.cpu().numpy())

        avg_val_loss = total_val_loss / val_count
        val_loss_history.append(avg_val_loss)

        y_true_arr = np.array(y_true)
        y_pred_arr = np.array(y_pred)

        auROC = roc_auc_score(y_true_arr, y_pred_arr)
        auPRC = average_precision_score(y_true_arr, y_pred_arr)
        y_pred_binary = (y_pred_arr > 0.5).astype(np.int32)
        tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_binary).ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        fdr = fp / (tp + fp) if (tp + fp) > 0 else 0
        accuracy, f1, mcc = calc_metrics(torch.tensor(y_pred), torch.tensor(y_true))

        scheduler.step(avg_val_loss)

        spent_time = time.time() - st
        improved = "★ NEW BEST" if mcc > best_mcc else ""
        print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {avg_train_loss:.4f} "
              f"Val Loss: {avg_val_loss:.4f} LR: {optimizer.param_groups[0]['lr']:.2e}")
        print(f"  AUROC: {auROC:.4f} AUPRC: {auPRC:.4f} ACC: {accuracy:.4f} "
              f"F1: {f1:.4f} MCC: {mcc:.4f}")
        print(f"  SN: {sensitivity:.4f} SP: {specificity:.4f} FDR: {fdr:.4f} "
              f"| {spent_time/60:.1f}min {improved}")

        # TensorBoard logging
        writer_log.add_scalar('Loss/train', avg_train_loss, epoch)
        writer_log.add_scalar('Loss/val', avg_val_loss, epoch)
        writer_log.add_scalar('Accuracy/val', accuracy, epoch)
        writer_log.add_scalar('F1_Score/val', f1, epoch)
        writer_log.add_scalar('MCC/val', mcc, epoch)
        writer_log.add_scalar('AUROC/val', auROC, epoch)
        writer_log.add_scalar('AUPRC/val', auPRC, epoch)
        writer_log.add_scalar('Sensitivity/val', sensitivity, epoch)
        writer_log.add_scalar('Specificity/val', specificity, epoch)
        writer_log.add_scalar('FDR/val', fdr, epoch)

        # CSV log
        with open(filename, 'a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([epoch, auROC, auPRC, accuracy, f1, mcc,
                             avg_train_loss, avg_val_loss,
                             sensitivity, specificity, fdr])

        # Save the best model
        if mcc > best_mcc:
            best_mcc = mcc
            min_not_update_count = 0
            torch.save(model.state_dict(), f'{model_output_dir}/best_model.pth')
        else:
            min_not_update_count += 1

        if min_not_update_count > patience:
            print(f'Early stopping at epoch {epoch+1}!')
            break
        if spent_time > 6000:
            print('Time limit reached.')
            break

    writer_log.close()

    # Plot train/val loss curves
    plt.figure(figsize=(10, 6))
    epochs_range = range(1, len(train_loss_history) + 1)
    plt.plot(epochs_range, train_loss_history, label='Train Loss', linewidth=1.5)
    plt.plot(epochs_range, val_loss_history, label='Val Loss', linewidth=1.5)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Full Training - Train & Val Loss Curve', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    loss_fig_path = f'{model_output_dir}/loss_curve.png'
    plt.savefig(loss_fig_path, dpi=150)
    plt.close()
    print(f'Loss curve saved to {loss_fig_path}')

    # Rename the log file with a final timestamp
    final_time = time.strftime("%Y%m%d-%H%M%S")
    final_filename = f"{model_output_dir}/final_training_log_{final_time}.csv"
    os.rename(filename, final_filename)
    print(f"\nTraining complete. best_mcc={best_mcc:.4f}")
    print(f"Model saved to {model_output_dir}/best_model.pth")
    print(f"Log saved to {final_filename}")


if __name__ == "__main__":
    run()
