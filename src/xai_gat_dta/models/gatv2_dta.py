"""Edge-aware graph regression with a trainable multiscale sequence encoder."""

import torch
from torch import nn
from torch_geometric.nn import GATv2Conv, global_max_pool, global_mean_pool


class GATv2DTA(nn.Module):
    def __init__(
        self, protein_dim=128, hidden=128, heads=4, dropout=0.2, *, readout_dropout_only=False
    ):
        super().__init__()
        self.configuration = {
            "protein_dim": protein_dim,
            "hidden": hidden,
            "heads": heads,
            "dropout": dropout,
        }
        # Preserve the original configuration and state keys for historical runs.
        if readout_dropout_only:
            self.configuration["readout_dropout_only"] = True
        graph_dropout = 0.0 if readout_dropout_only else dropout
        self.embedding_xt = nn.Embedding(26, protein_dim, padding_idx=0)
        self.filters = nn.ModuleList(
            nn.Conv1d(protein_dim, hidden, k, padding=k // 2) for k in (3, 5, 7)
        )
        self.layers = nn.ModuleList(
            GATv2Conv(size, hidden, heads=heads, concat=False, edge_dim=14, dropout=graph_dropout)
            for size in (44, hidden, hidden)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in self.layers)
        self.dropout = nn.Dropout(graph_dropout)
        self.head = nn.Sequential(
            nn.Linear(8 * hidden, hidden),
            nn.GELU(),
            nn.Identity() if readout_dropout_only else nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            # Inverted dropout immediately before an affine map preserves the
            # expected prediction at fixed weights. Max pooling and GELU need not.
            *([nn.Dropout(dropout)] if readout_dropout_only else []),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, graph, protein, protein_mask):
        return self.forward_embedded(graph, self.embedding_xt(protein), protein_mask)

    def forward_embedded(self, graph, emb, mask):
        if graph.x.size(-1) != 44 or graph.edge_attr.shape != (graph.edge_index.size(1), 14):
            raise ValueError("Invalid atom or bond dimensions")
        if emb.shape[:2] != mask.shape or not mask.any(1).all():
            raise ValueError("Invalid protein mask")
        x = graph.x
        for i, (conv, norm) in enumerate(zip(self.layers, self.norms)):
            y = conv(x, graph.edge_index, graph.edge_attr)
            x = self.dropout(torch.nn.functional.gelu(norm(y if i == 0 else x + y)))
        pooled = [global_mean_pool(x, graph.batch), global_max_pool(x, graph.batch)]
        valid = mask.unsqueeze(1)
        seq = emb.transpose(1, 2) * valid
        for conv in self.filters:
            y = torch.nn.functional.gelu(conv(seq))
            pooled.extend(
                [(y * valid).sum(2) / valid.sum(2), y.masked_fill(~valid, -torch.inf).amax(2)]
            )
        return self.head(torch.cat(pooled, dim=1)).squeeze(-1)
