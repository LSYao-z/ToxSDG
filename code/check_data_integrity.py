"""
check_data_integrity.py
Verify that all raw and processed data files are consistent.

Checks:
    1. CSV vs FASTA: same sequences, same order
    2. CSV vs PDB structures: one PDB per sequence
    3. CSV vs NPZ embeddings: one NPZ per sequence
    4. Heterogeneous graph file exists

Usage (from the repository root):
    python code/check_data_integrity.py
"""

import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(REPO_ROOT, 'data')
RAW_DIR = os.path.join(DATA_ROOT, 'raw')
PROCESSED_DIR = os.path.join(DATA_ROOT, 'processed')

SPLITS = ['train', 'test']

FAILURES = []


def check(split):
    print(f"\n=== {split} ===")
    csv_path = os.path.join(RAW_DIR, f'{split}_sequence.csv')
    fasta_path = os.path.join(RAW_DIR, f'{split}_sequence.fasta')
    structures_dir = os.path.join(RAW_DIR, f'{split}_structures')
    embeddings_dir = os.path.join(PROCESSED_DIR, f'{split}_embeddings')
    graph_path = os.path.join(PROCESSED_DIR, f'{split}_graph.bin')

    if not os.path.exists(csv_path):
        print(f"  [FAIL] missing CSV: {csv_path}")
        FAILURES.append(csv_path)
        return

    df = pd.read_csv(csv_path, index_col=0)
    seqs = df['sequence'].tolist()
    print(f"  CSV: {len(seqs)} sequences, "
          f"labels {df['label'].value_counts().to_dict()}")

    # 1. FASTA
    fasta_seqs = []
    with open(fasta_path) as f:
        for line in f:
            if not line.startswith('>'):
                fasta_seqs.append(line.strip())
    if fasta_seqs == seqs:
        print("  FASTA: OK (same sequences, same order)")
    else:
        print("  [FAIL] FASTA mismatch with CSV")
        FAILURES.append(fasta_path)

    # 2. PDB structures
    pdb_names = {f[:-4] for f in os.listdir(structures_dir) if f.endswith('.pdb')}
    missing_pdb = len(set(seqs) - pdb_names)
    extra_pdb = len(pdb_names - set(seqs))
    if missing_pdb == 0 and extra_pdb == 0:
        print(f"  PDB: OK ({len(pdb_names)} files)")
    else:
        print(f"  [FAIL] PDB: missing {missing_pdb}, extra {extra_pdb}")
        FAILURES.append(structures_dir)

    # 3. NPZ embeddings
    npz_names = {f[:-4] for f in os.listdir(embeddings_dir) if f.endswith('.npz')}
    missing_npz = len(set(seqs) - npz_names)
    extra_npz = len(npz_names - set(seqs))
    if missing_npz == 0 and extra_npz == 0:
        print(f"  NPZ: OK ({len(npz_names)} files)")
    else:
        print(f"  [FAIL] NPZ: missing {missing_npz}, extra {extra_npz}")
        FAILURES.append(embeddings_dir)

    # 4. Feature dimension check (first file)
    first_seq = seqs[0]
    npz_path = os.path.join(embeddings_dir, f'{first_seq}.npz')
    if os.path.exists(npz_path):
        with np.load(npz_path) as z:
            shape = z['wildtype_seq'].shape
        print(f"  NPZ feature shape ({first_seq[:10]}...): {shape} "
              f"(expect (L, 2560))")

    # 5. Graph file
    if os.path.exists(graph_path):
        print(f"  Graph file: OK ({os.path.basename(graph_path)}, "
              f"{os.path.getsize(graph_path)/1e6:.1f} MB)")
    else:
        print(f"  [FAIL] missing graph file: {graph_path}")
        FAILURES.append(graph_path)


if __name__ == "__main__":
    for split in SPLITS:
        check(split)
    print("\n" + "=" * 50)
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} issue(s) found.")
        sys.exit(1)
    else:
        print("All data integrity checks passed.")
