"""
predict.py
Run ToxSDG inference on an independent test set.

Loads a trained checkpoint (best_model.pth), predicts toxicity
probabilities for each test peptide, saves results to
result/<run>/predictions.csv, and (if labels are present) reports
full classification metrics.

Model definitions are shared with train.py via code/model.py.
"""

import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import dgl
from torch.utils.data import DataLoader
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             f1_score, matthews_corrcoef, accuracy_score,
                             confusion_matrix)

# Shared model definitions (code/model.py)
from model import RGATModel  # noqa: E402

# ---------------------------------------------------------------------------
# Paths (edit these to point at your data / checkpoint)
# ---------------------------------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_CSV = os.path.join(REPO_ROOT, 'data', 'raw', 'test_sequence.csv')
EMBEDDING_DIR = os.path.join(REPO_ROOT, 'data', 'processed', 'test_embeddings')
GRAPH_FILE = os.path.join(REPO_ROOT, 'data', 'processed', 'test_graph.bin')
MODEL_PATH = os.path.join(REPO_ROOT, 'output_model', 'best_model.pth')
OUTPUT_DIR = os.path.join(REPO_ROOT, 'result')


class GraphDataset(torch.utils.data.Dataset):
    """Heterogeneous graph dataset for inference."""

    def __init__(self, csv_path, dir_path, indexes=None):
        super().__init__()
        self.dir_path = dir_path
        self.graphs, _ = dgl.load_graphs(GRAPH_FILE)
        self.df = pd.read_csv(csv_path, index_col=0)
        self.uni_to_index = {uni: idx for idx, uni in enumerate(self.df['sequence'])}
        self.indexes = self.df.index if indexes is None else indexes

    def __getitem__(self, i):
        idx = self.indexes[i]
        row = self.df.loc[idx]
        graph_index = self.uni_to_index[row['sequence']]
        graph = self.graphs[graph_index].clone()
        feat = np.load(os.path.join(self.dir_path, row.sequence + '.npz'))
        graph.nodes['residue'].data['wildtype_seq'] = torch.from_numpy(feat['wildtype_seq'])
        return graph, row['sequence']

    def __len__(self):
        return len(self.indexes)


def hetero_collate_fn(batch):
    """Collate function for batching heterogeneous graphs."""
    graphs, uni_ids = zip(*batch)
    return dgl.batch(graphs), uni_ids


def infer(model, dataloader, device):
    """Run inference; returns predicted probabilities and sequence IDs.

    The model outputs logits, so a manual sigmoid is applied.
    """
    model.eval()
    all_preds, all_ids = [], []
    with torch.no_grad():
        for graph, uni_ids in dataloader:
            graph = graph.to(device)
            wildtype_seq = graph.nodes['residue'].data['wildtype_seq']
            logits = model(graph, wildtype_seq)
            preds = torch.sigmoid(logits).cpu().numpy()
            all_preds.append(preds)
            all_ids.extend(uni_ids)
    return np.concatenate(all_preds), all_ids


def print_metrics(y_true, y_pred_prob, title="Evaluation Results", threshold=0.5):
    """Print the full set of classification metrics."""
    y_pred_binary = (y_pred_prob > threshold).astype(np.int32)
    accuracy = accuracy_score(y_true, y_pred_binary)
    f1 = f1_score(y_true, y_pred_binary)
    mcc = matthews_corrcoef(y_true, y_pred_binary)
    auROC = roc_auc_score(y_true, y_pred_prob)
    auPRC = average_precision_score(y_true, y_pred_prob)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    fdr = fp / (tp + fp) if (tp + fp) > 0 else 0

    print("=" * 60)
    print(title)
    print("=" * 60)
    print(f"  Accuracy:    {accuracy:.4f}")
    print(f"  F1 Score:    {f1:.4f}")
    print(f"  MCC:         {mcc:.4f}")
    print(f"  AUROC:       {auROC:.4f}")
    print(f"  AUPRC:       {auPRC:.4f}")
    print(f"  Sensitivity: {sensitivity:.4f}")
    print(f"  Specificity: {specificity:.4f}")
    print(f"  FDR:         {fdr:.4f}")
    print("-" * 60)
    print(f"  TP: {tp}  FP: {fp}  TN: {tn}  FN: {fn}")
    print("=" * 60)


def run_inference():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(TEST_CSV, index_col=0)
    test_dataset = GraphDataset(TEST_CSV, EMBEDDING_DIR, df.index)
    test_dataloader = DataLoader(
        test_dataset, batch_size=256, shuffle=False,
        drop_last=False, collate_fn=hetero_collate_fn
    )

    sample_graph, _ = test_dataset[0]
    feature_dim = sample_graph.nodes['residue'].data['wildtype_seq'].shape[-1]
    print(f"Feature dim: {feature_dim}")
    print(f"Loading model: {MODEL_PATH}")

    model = RGATModel(
        in_dim=feature_dim,
        hidden_dim=128,
        num_rgat_layers=4,
        num_heads=4,
        feat_drop=0.05,
        attn_drop=0.05,
        dropout_rate=0.5
    ).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))

    predictions, _ = infer(model, test_dataloader, device)
    preds_flat = predictions.flatten()

    result_df = df.copy()
    result_df['predicted_probability'] = preds_flat
    output_path = f'{OUTPUT_DIR}/predictions.csv'
    result_df.to_csv(output_path)
    print(f"Predictions saved to '{output_path}'")

    if 'label' in df.columns:
        y_true = df['label'].values
        print_metrics(y_true, preds_flat,
                      title="ToxSDG Model - Independent Test Set Results")


if __name__ == "__main__":
    run_inference()
