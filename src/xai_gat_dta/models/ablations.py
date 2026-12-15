"""Single-component variants for paired development experiments only."""

from torch import nn
from torch_geometric.nn import GCNConv

from .gatv2_dta import GATv2DTA


class _GraphConvolution(nn.Module):
    """Use the same atom graph, ignoring the 14 bond features in this control."""

    def __init__(self, source_dim, hidden):
        super().__init__()
        self.conv = GCNConv(source_dim, hidden)

    def forward(self, x, edge_index, edge_attr):
        return self.conv(x, edge_index)


def development_variant(variant, config):
    """Construct a fresh model. Keep the original control constructor unchanged."""
    model = GATv2DTA(**config)
    width = model.configuration["hidden"]
    if variant == "single-width":
        # A width-five filter bank with 3h channels has the same number of
        # coefficients as h channels at each of widths 3, 5, and 7.
        model.filters = nn.ModuleList(
            [nn.Conv1d(model.configuration["protein_dim"], 3 * width, 5, padding=2)]
        )
    elif variant == "gcn":
        model.layers = nn.ModuleList(_GraphConvolution(size, width) for size in (44, width, width))
    else:
        raise ValueError("Use single-width or gcn")
    model.configuration["ablation"] = variant
    return model
