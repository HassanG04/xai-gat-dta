"""Proposed edge-aware GATv2 and masked ESM-2 pooling model."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool


class GATv2DTA(nn.Module):
    def __init__(self, protein_dim: int = 480, hidden: int = 128, heads: int = 4, dropout: float = .2):
        super().__init__()
        self.dropout = dropout
        self.configuration = {"protein_dim": protein_dim, "hidden": hidden,
                              "heads": heads, "dropout": dropout}
        self.conv1 = GATv2Conv(44, hidden, heads=heads, edge_dim=14, dropout=dropout, add_self_loops=True)
        self.norm1 = nn.LayerNorm(hidden * heads)
        self.conv2 = GATv2Conv(hidden * heads, hidden, heads=1, edge_dim=14, dropout=dropout,
                               add_self_loops=True)
        self.norm2 = nn.LayerNorm(hidden)
        self.residual = nn.Linear(hidden * heads, hidden, bias=False)
        self.drug_proj = nn.Linear(hidden, hidden)
        self.protein_proj = nn.Sequential(nn.Linear(protein_dim, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.head = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(hidden // 2, 1))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, graph, protein: torch.Tensor, protein_mask: torch.Tensor) -> torch.Tensor:
        if graph.x.shape[-1] != 44 or graph.edge_attr.shape != (graph.edge_index.shape[1], 14):
            raise ValueError("Expected GATv2 x=[N,44] and edge_attr=[E,14]")
        x0 = graph.x
        x = F.dropout(F.gelu(self.norm1(self.conv1(x0, graph.edge_index, graph.edge_attr))),
                      self.dropout, self.training)
        x = F.gelu(self.norm2(self.conv2(x, graph.edge_index, graph.edge_attr)) + self.residual(x))
        x = F.dropout(x, self.dropout, self.training)
        drug = self.drug_proj(global_mean_pool(x, graph.batch))
        if protein.ndim != 3 or protein_mask.shape != protein.shape[:2]:
            raise ValueError("protein/mask shapes must be [B,L,D] and [B,L]")
        mask = protein_mask.unsqueeze(-1).to(protein.dtype)
        pooled = (protein * mask).sum(1) / mask.sum(1).clamp_min(1)
        prediction = self.head(torch.cat((drug, self.protein_proj(pooled)), dim=-1)).squeeze(-1)
        if not torch.isfinite(prediction).all():
            raise FloatingPointError("GATv2 model produced non-finite predictions")
        return prediction
