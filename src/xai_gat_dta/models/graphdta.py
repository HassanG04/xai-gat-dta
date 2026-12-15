"""GraphDTA GAT baseline network adapted from the pinned official architecture."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv, global_max_pool


class GraphDTAGAT(nn.Module):
    """Original GATNet dimensions with project-provided protein sequence tokens."""

    def __init__(
        self, protein_vocab_size: int = 25, protein_length: int = 1000, dropout: float = 0.2
    ):
        super().__init__()
        self.dropout = dropout
        self.configuration = {
            "protein_vocab_size": protein_vocab_size,
            "protein_length": protein_length,
            "dropout": dropout,
        }
        self.gat1 = GATConv(78, 78, heads=10, dropout=dropout)
        self.gat2 = GATConv(780, 128, dropout=dropout)
        self.drug_fc = nn.Linear(128, 128)
        self.embedding_xt = nn.Embedding(protein_vocab_size + 1, 128, padding_idx=0)
        self.protein_conv = nn.Conv1d(protein_length, 32, kernel_size=8)
        self.protein_fc = nn.Linear(32 * (128 - 8 + 1), 128)
        self.fc1 = nn.Linear(256, 1024)
        self.fc2 = nn.Linear(1024, 256)
        self.out = nn.Linear(256, 1)

    def forward(self, graph, protein: torch.Tensor) -> torch.Tensor:
        expected_length = self.configuration["protein_length"]
        if protein.ndim != 2 or protein.shape[1] != expected_length:
            raise ValueError(f"GraphDTA protein input must be int64 [batch, {expected_length}]")
        xt = self.embedding_xt(protein.long())
        return self.forward_embedded(graph, xt)

    def forward_embedded(self, graph, xt):
        x = F.dropout(graph.x, self.dropout, self.training)
        x = F.elu(self.gat1(x, graph.edge_index))
        x = F.dropout(x, self.dropout, self.training)
        x = F.elu(self.gat2(x, graph.edge_index))
        x = F.relu(self.drug_fc(global_max_pool(x, graph.batch)))
        xt = F.relu(self.protein_conv(xt))
        xt = F.relu(self.protein_fc(xt.flatten(1)))
        x = torch.cat((x, xt), dim=1)
        x = F.dropout(F.relu(self.fc1(x)), self.dropout, self.training)
        x = F.dropout(F.relu(self.fc2(x)), self.dropout, self.training)
        result = self.out(x).squeeze(-1)
        if not torch.isfinite(result).all():
            raise FloatingPointError("GraphDTA produced non-finite predictions")
        return result
