import os

import numpy as np
import pandas as pd
import torch
import dgl
from biopandas.pdb import PandasPdb
from prody import ANM

# ---------------------------------------------------------------------------
# Config (as in the ToxSDG paper)
# ---------------------------------------------------------------------------
DISTANCE_THRESHOLD = 8.0  # Angstrom
CORR_THRESHOLD = 0.35     # correlation edge threshold (tau_c)
N_MODES = 20              # number of ANM modes (K = min(20, 3N-7))
HESSIAN_CUTOFF = 15.0     # Angstrom
HESSIAN_GAMMA = 1.0

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(REPO_ROOT, 'data')
RAW_DIR = os.path.join(DATA_ROOT, 'raw')
PROCESSED_DIR = os.path.join(DATA_ROOT, 'processed')

SPLITS = {
    'train': {
        'csv': 'train_sequence.csv',
        'structures': 'train_structures',
        'graph_file': 'train_graph.bin',
    },
    'test': {
        'csv': 'test_sequence.csv',
        'structures': 'test_structures',
        'graph_file': 'test_graph.bin',
    },
}


def generate_distance_edges(coords, threshold=DISTANCE_THRESHOLD):
    """Static distance edges: residue pairs closer than `threshold` A."""
    all_diffs = np.expand_dims(coords, axis=1) - np.expand_dims(coords, axis=0)
    distance = np.sqrt(np.sum(np.power(all_diffs, 2), axis=-1))
    adj = distance < threshold
    u, v = np.nonzero(adj)
    return u, v


def generate_anm_correlation_edges(coords, corr_threshold=CORR_THRESHOLD,
                                   n_modes=N_MODES):
    """Dynamic correlation edges from ANM cross-correlation matrix.

    Args:
        coords: residue coordinates (N, 3)
        corr_threshold: pairs with |correlation| > threshold get an edge
        n_modes: number of vibration modes used
    Returns:
        u, v: source/target node indices of correlation edges
    """
    n_residues = coords.shape[0]

    if n_residues < 3:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    try:
        anm = ANM('peptide')
        anm.buildHessian(coords, cutoff=HESSIAN_CUTOFF, gamma=HESSIAN_GAMMA)

        n_calc_modes = min(n_modes, 3 * n_residues - 7)
        if n_calc_modes < 1:
            return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

        anm.calcModes(n_modes=n_calc_modes)

        eigvecs = anm.getEigvecs()  # (3N, n_modes)
        eigvals = anm.getEigvals()  # (n_modes,)

        n_atoms = n_residues
        cross_corr = np.zeros((n_atoms, n_atoms))

        for mode_idx in range(n_calc_modes):
            mode_vec = eigvecs[:, mode_idx]
            eigenvalue = eigvals[mode_idx]
            if eigenvalue < 1e-8:
                continue
            # Vectorised computation: (N,3) x (N,3).T -> (N,N) correlation
            mode_3d = mode_vec.reshape(n_atoms, 3)
            cross_corr += mode_3d @ mode_3d.T / eigenvalue

        # Normalise by diagonal (sqrt of diagonal, absolute for stability)
        diag = np.sqrt(np.abs(np.diag(cross_corr)))
        diag[diag < 1e-10] = 1e-10
        norm_matrix = np.outer(diag, diag)
        cross_corr_normalized = cross_corr / norm_matrix

        adj = np.abs(cross_corr_normalized) > corr_threshold
        np.fill_diagonal(adj, False)
        u, v = np.nonzero(adj)

        return u, v

    except Exception as e:
        print(f"ANM failed: {e}, using empty correlation edges")
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)


def generate_heterograph(coords, distance_threshold=DISTANCE_THRESHOLD,
                         corr_threshold=CORR_THRESHOLD, n_modes=N_MODES):
    """Build a heterogeneous graph with 'distance' and 'correlation' edges."""
    n_residues = coords.shape[0]

    dist_u, dist_v = generate_distance_edges(coords, distance_threshold)
    corr_u, corr_v = generate_anm_correlation_edges(coords, corr_threshold,
                                                    n_modes)

    graph_data = {
        ('residue', 'distance', 'residue'): (
            torch.from_numpy(dist_u.astype(np.int64)),
            torch.from_numpy(dist_v.astype(np.int64))
        ),
        ('residue', 'correlation', 'residue'): (
            torch.from_numpy(corr_u.astype(np.int64)),
            torch.from_numpy(corr_v.astype(np.int64))
        ),
    }

    hetero_graph = dgl.heterograph(graph_data,
                                   num_nodes_dict={'residue': n_residues})
    return hetero_graph


def aggre(s):
    if type(s.values[0]) == str:
        return s.values[0]
    return np.mean(s)


aa_map = {'VAL': 'V', 'PRO': 'P', 'ASN': 'N', 'GLU': 'E', 'ASP': 'D', 'ALA': 'A',
          'THR': 'T', 'SER': 'S', 'LEU': 'L', 'LYS': 'K', 'GLY': 'G', 'GLN': 'Q',
          'ILE': 'I', 'PHE': 'F', 'CYS': 'C', 'TRP': 'W', 'ARG': 'R', 'TYR': 'Y',
          'HIS': 'H', 'MET': 'M'}


def build_graphs(split_name, split_cfg):
    """Build the heterogeneous graphs for one split."""
    csv_path = os.path.join(RAW_DIR, split_cfg['csv'])
    structures_dir = os.path.join(RAW_DIR, split_cfg['structures'])
    out_path = os.path.join(PROCESSED_DIR, split_cfg['graph_file'])
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    df = pd.read_csv(csv_path)
    graphs = []

    for index, row in df.iterrows():
        print(f"Building heterograph {index+1}/{len(df)}: {row.sequence[:30]}...")
        atom_df = PandasPdb().read_pdb(
            os.path.join(structures_dir, f'{row.sequence}.pdb'))
        atom_df = atom_df.df['ATOM']
        residue_df = (atom_df.groupby('residue_number', as_index=False)
                      .agg(aggre).sort_values('residue_number'))
        del atom_df

        coords = residue_df.loc[:, ['x_coord', 'y_coord', 'z_coord']].values

        # Heterogeneous graph: distance edges + ANM correlation edges
        graph = generate_heterograph(coords)
        graphs.append(graph)

    dgl.save_graphs(out_path, graphs)
    print(f"Saved {len(graphs)} heterogeneous graphs to {out_path}")


if __name__ == "__main__":
    for split_name, split_cfg in SPLITS.items():
        build_graphs(split_name, split_cfg)
    print("All done.")
