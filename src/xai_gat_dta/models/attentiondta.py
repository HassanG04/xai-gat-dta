"""Independent PyTorch port of Zhao et al. TCBB, DOI 10.1109/TCBB.2022.3170365."""

import math

import torch
from torch import nn


def _cnn(kernels):
    layers = []
    for a, b, k in zip((128, 32, 64), (32, 64, 96), kernels):
        layers.extend([nn.Conv1d(a, b, k), nn.ReLU()])
    return nn.Sequential(*layers)


class AttentionDTA(nn.Module):
    def __init__(self, heads=8, dropout=0.1):
        super().__init__()
        self.configuration = {"heads": heads, "dropout": dropout}
        self.heads = heads
        self.drug_embed = nn.Embedding(65, 128, padding_idx=0)
        self.embedding_xt = nn.Embedding(26, 128, padding_idx=0)
        self.drug = _cnn((4, 6, 8))
        self.protein = _cnn((4, 8, 12))
        self.left = nn.Linear(96, 96 * heads)
        self.right = nn.Linear(96, 96 * heads)
        self.head = nn.Sequential(
            nn.Linear(192, 1024),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 1024),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.LeakyReLU(),
            nn.Linear(512, 1),
        )
        for p in self.parameters():
            if p.ndim > 1:
                nn.init.xavier_uniform_(p)
        nn.init.constant_(self.head[-1].bias, 5.0)
        with torch.no_grad():
            self.drug_embed.weight[0].zero_()
            self.embedding_xt.weight[0].zero_()

    def forward(self, smiles, protein):
        return self.forward_embedded(self.drug_embed(smiles), self.embedding_xt(protein))

    def forward_embedded(self, smiles, protein):
        drug = self.drug(smiles.transpose(1, 2))
        target = self.protein(protein.transpose(1, 2))

        def heads(x, layer):
            # Keep the published implementation's contiguous head layout.
            return layer(x.transpose(1, 2)).relu().reshape(x.size(0), self.heads, x.size(2), 96)

        scores = (
            (heads(drug, self.left) @ heads(target, self.right).transpose(2, 3) / math.sqrt(96))
            .tanh()
            .mean(1)
        )
        d = (drug * scores.sum(2).tanh().unsqueeze(1)).amax(2)
        p = (target * scores.sum(1).tanh().unsqueeze(1)).amax(2)
        return self.head(torch.cat((d, p), dim=1)).squeeze(-1)
