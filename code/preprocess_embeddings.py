"""
preprocess_embeddings.py
Generate ESM2 residue embeddings for all peptides.

For each peptide:
    1. Read the structure from data/raw/<split>_structures/<seq>.pdb
    2. Recover the residue sequence from PDB atoms
    3. Encode it with ESM2 (facebook/esm2_t36_3B_UR50D) to obtain
       residue-level embeddings (hidden states of the last layer)
    4. Save node features as <seq>.npz

The heterogeneous graph files (train_graph.bin / test_graph.bin) are
generated separately by preprocess_graph.py; run that script AFTER this
one to produce the complete processed datasets.

Output layout (data/processed/):
    train_embeddings/  <- <seq>.npz
    test_embeddings/   <- <seq>.npz
"""

import os

import numpy as np
import pandas as pd
import torch
from biopandas.pdb import PandasPdb
from transformers import AutoTokenizer, AutoModel, AutoConfig

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
ESM_MODEL = "facebook/esm2_t36_3B_UR50D"  # ESM2-3B (2560-dim embeddings)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(REPO_ROOT, 'data')
RAW_DIR = os.path.join(DATA_ROOT, 'raw')
PROCESSED_DIR = os.path.join(DATA_ROOT, 'processed')

SPLITS = {
    'train': {
        'csv': 'train_sequence.csv',
        'structures': 'train_structures',
        'output': 'train_embeddings',
    },
    'test': {
        'csv': 'test_sequence.csv',
        'structures': 'test_structures',
        'output': 'test_embeddings',
    },
}


aa_map = {'VAL': 'V', 'PRO': 'P', 'ASN': 'N', 'GLU': 'E', 'ASP': 'D', 'ALA': 'A',
          'THR': 'T', 'SER': 'S', 'LEU': 'L', 'LYS': 'K', 'GLY': 'G', 'GLN': 'Q',
          'ILE': 'I', 'PHE': 'F', 'CYS': 'C', 'TRP': 'W', 'ARG': 'R', 'TYR': 'Y',
          'HIS': 'H', 'MET': 'M'}


def aggre(s):
    if type(s.values[0]) == str:
        return s.values[0]
    return np.mean(s)


# ---------------------------------------------------------------------------
# ESM2 setup
# ---------------------------------------------------------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

tokenizer = AutoTokenizer.from_pretrained(ESM_MODEL)
config = AutoConfig.from_pretrained(ESM_MODEL, output_hidden_states=True)
config.hidden_dropout = 0.
config.hidden_dropout_prob = 0.
config.attention_dropout = 0.
config.attention_probs_dropout_prob = 0.
encoder = AutoModel.from_pretrained(ESM_MODEL, config=config).to(device).eval()
print("ESM model loaded")


def seq_encode(seq):
    spaced_seq = " ".join(list(seq))
    inputs = tokenizer.encode_plus(
        spaced_seq,
        return_tensors=None,
        add_special_tokens=True,
        max_length=60,
        padding=True,
        truncation=True
    )
    for k, v in inputs.items():
        inputs[k] = torch.tensor(v, dtype=torch.long).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = encoder(input_ids=inputs['input_ids'],
                          attention_mask=inputs['attention_mask'])
    last_hidden_states = outputs[0]
    encoded_seq = last_hidden_states[inputs['attention_mask'].bool()][1:-1]
    return encoded_seq


def process_split(split_name, split_cfg):
    csv_path = os.path.join(RAW_DIR, split_cfg['csv'])
    structures_dir = os.path.join(RAW_DIR, split_cfg['structures'])
    output_dir = os.path.join(PROCESSED_DIR, split_cfg['output'])
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(csv_path)

    for index, row in df.iterrows():
        atom_df = PandasPdb().read_pdb(
            os.path.join(structures_dir, f'{row.sequence}.pdb'))
        atom_df = atom_df.df['ATOM']
        residue_df = (atom_df.groupby('residue_number', as_index=False)
                      .agg(aggre).sort_values('residue_number'))
        del atom_df
        residue_df['letter'] = residue_df.residue_name.map(aa_map)

        pdb_seq = ''.join(residue_df.letter.values)

        # ESM2 residue embeddings
        encoded_pdb_seq = seq_encode(pdb_seq).cpu().numpy()

        np.savez_compressed(os.path.join(output_dir, row.sequence),
                            wildtype_seq=encoded_pdb_seq)

    print(f"[{split_name}] Processed {len(df)} peptides -> {output_dir}")


if __name__ == "__main__":
    for split_name, split_cfg in SPLITS.items():
        process_split(split_name, split_cfg)
    print("All done.")
