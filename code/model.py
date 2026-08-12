"""
ToxSDG model definitions (shared by train.py and predict.py).

Model architecture (as described in the ToxSDG paper):
    1. Input layer: LayerNorm + Linear -> hidden_dim
    2. R-GAT layers x4: relation-specific attention over 'distance' and
       'correlation' edge types (multi-head, flattened)
    3. Jumping-Knowledge (JK) concatenation: h0 || h1 || h2 || h3 || h4
    4. Graph-level readout: mean pooling over residue nodes
    5. MLP classifier (funnel-shaped), outputs logits (no sigmoid;
       used with BCEWithLogitsLoss)

All module definitions are taken verbatim from the original train.py /
predict.py so that checkpoints trained with the original scripts remain
compatible.
"""

import torch
import torch.nn as nn
import dgl
import dgl.nn.pytorch as dglnn

# Edge types of the heterogeneous peptide graph
ETYPES = ['distance', 'correlation']


class RGATLayer(nn.Module):
    """Single R-GAT layer using GATConv over multiple edge types."""

    def __init__(self, in_dim, out_dim, etypes, num_heads=4, activation=None,
                 feat_drop=0.05, attn_drop=0.05, dropout=0.0):
        super().__init__()
        assert out_dim % num_heads == 0, \
            f"out_dim ({out_dim}) must be divisible by num_heads ({num_heads})"
        self.num_heads = num_heads
        self.out_dim_per_head = out_dim // num_heads

        self.conv = dglnn.HeteroGraphConv(
            {etype: dglnn.GATConv(
                in_dim, self.out_dim_per_head, num_heads,
                feat_drop=feat_drop, attn_drop=attn_drop,
                allow_zero_in_degree=True)
             for etype in etypes},
            aggregate='sum'
        )
        self.batch_norm = nn.BatchNorm1d(out_dim)
        self.activation = activation
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

    def forward(self, g, h_dict):
        h_dict = self.conv(g, h_dict)
        out = {}
        for ntype, h in h_dict.items():
            # GATConv output shape: (N, num_heads, out_dim_per_head)
            # flatten heads: (N, num_heads * out_dim_per_head) = (N, out_dim)
            h = h.reshape(h.shape[0], -1)
            h = self.batch_norm(h)
            if self.activation is not None:
                h = self.activation(h)
            if self.dropout is not None:
                h = self.dropout(h)
            out[ntype] = h
        return out


class RGAT_JK(nn.Module):
    """Relational Graph Attention Network with Jumping-Knowledge concat.

    All conv-layer outputs share dimension `hidden_dim`; the JK
    concatenation yields an output dimension of
    hidden_dim * (1 + num_layers).
    """

    def __init__(self, in_dim, hidden_dim, etypes, num_layers=4, num_heads=4,
                 feat_drop=0.05, attn_drop=0.05, dropout=0.5):
        super().__init__()
        self.etypes = etypes
        self.num_layers = num_layers

        # Input layer: map raw features into the hidden dimension
        self.input_layer = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU()
        )

        self.conv_layers = nn.ModuleList()
        for i in range(num_layers):
            self.conv_layers.append(
                RGATLayer(hidden_dim, hidden_dim, etypes,
                          num_heads=num_heads,
                          activation=nn.LeakyReLU(),
                          feat_drop=feat_drop,
                          attn_drop=attn_drop,
                          dropout=dropout)
            )

        self.out_dim = hidden_dim * (1 + num_layers)

    def forward(self, g, h):
        h = self.input_layer(h)

        # Collect layer outputs for JK concatenation
        layer_outputs = [h]  # h0: input layer output

        h_dict = {'residue': h}
        for conv_layer in self.conv_layers:
            h_dict = conv_layer(g, h_dict)
            layer_outputs.append(h_dict['residue'])  # h1, h2, ...

        jk_out = torch.cat(layer_outputs, dim=-1)
        return jk_out


class RGATModel(nn.Module):
    """Full ToxSDG model: R-GAT-JK encoder + mean readout + MLP classifier."""

    def __init__(self, in_dim, hidden_dim, num_rgat_layers=4, num_heads=4,
                 feat_drop=0.05, attn_drop=0.05, dropout_rate=0.5):
        super().__init__()

        self.rgat = RGAT_JK(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            etypes=ETYPES,
            num_layers=num_rgat_layers,
            num_heads=num_heads,
            feat_drop=feat_drop,
            attn_drop=attn_drop,
            dropout=0.5
        )

        # Funnel-shaped MLP classifier; outputs logits (no Sigmoid,
        # used with BCEWithLogitsLoss)
        rgat_out_dim = self.rgat.out_dim  # hidden_dim * (1 + num_layers)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(rgat_out_dim, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 64),
            nn.LeakyReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 1),
        )

    def forward(self, g, wildtype_seq):
        node_h = self.rgat(g, wildtype_seq)

        # Graph-level mean readout (removes sequence-length dependence)
        with g.local_scope():
            g.nodes['residue'].data['h'] = node_h
            hg = dgl.readout_nodes(g, 'h', op='mean', ntype='residue')

        logits = self.classifier(hg)
        return logits
