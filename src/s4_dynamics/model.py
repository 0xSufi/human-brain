"""Graph neural operator for S4 dynamics.

Maps circuit structure (connectivity subgraph + static node features) plus a
dynamic drive (concurrently recorded activity of context units) to per-unit
activity traces of held-out target units.

Pure-torch implementation (no torch_geometric): message passing is a sparse
matrix multiply per layer over the flattened (clip x feature) axis. Multiple
adjacency relations (direct synaptic edges, connectome-derived coupling
edges) are aggregated with separate weights per layer.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConv(nn.Module):
    """Weighted GraphSAGE-style layer over R adjacency relations:
    h' = MLP([h, A_1 @ h, ..., A_R @ h]).

    h is [N, B, D] (N nodes, B clips sharing the same graph).
    """

    def __init__(self, dim: int, n_rel: int = 1, dropout: float = 0.1):
        super().__init__()
        self.n_rel = n_rel
        self.lin = nn.Sequential(
            nn.Linear((1 + n_rel) * dim, dim), nn.GELU(), nn.LayerNorm(dim)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, a_norms: list[torch.Tensor]) -> torch.Tensor:
        n, b, d = h.shape
        flat = h.reshape(n, b * d)
        aggs = [torch.sparse.mm(a, flat).view(n, b, d) for a in a_norms]
        return self.lin(self.drop(torch.cat([h] + aggs, dim=-1)))


class DynamicsGNN(nn.Module):
    """Predicts target-unit trace values per clip.

    Inputs per clip t:
      - dynamic features: context units' z-scored traces over a window
        [t-K, t+K] (zero-filled + mask for target units), plus global drive
        channels (PCA of the context population) at clip t
      - static features: standardized soma position, layer/area one-hots,
        connectome degree/size statistics, cell-type one-hots
    Structure enters through the normalized weighted adjacencies.
    """

    def __init__(self, n_dyn: int, n_static: int, hidden: int = 128,
                 n_layers: int = 3, n_rel: int = 1, dropout: float = 0.1):
        super().__init__()
        self.n_dyn = n_dyn
        self.inp = nn.Linear(n_dyn + n_static, hidden)
        self.convs = nn.ModuleList(
            [GraphConv(hidden, n_rel, dropout) for _ in range(n_layers)])
        self.out = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1)
        )

    def forward(self, dyn: torch.Tensor, stat: torch.Tensor,
                a_norms: list[torch.Tensor]) -> torch.Tensor:
        """dyn: [B, N, n_dyn]; stat: [N, n_static]; a_norms: sparse [N, N] x R.
        Returns [B, N] predicted (z-scored) activity."""
        b, n, _ = dyn.shape
        stat_b = stat.unsqueeze(0).expand(b, n, stat.shape[-1])
        h = self.inp(torch.cat([dyn, stat_b], dim=-1))  # [B, N, H]
        h = h.permute(1, 0, 2)  # [N, B, H]
        for conv in self.convs:
            h = h + conv(h, a_norms)  # residual
        h = h.permute(1, 0, 2)  # [B, N, H]
        return self.out(h).squeeze(-1)  # [B, N]
