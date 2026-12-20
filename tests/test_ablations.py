"""Regression checks for one-factor development controls on invented inputs."""

import pytest
import torch
from torch_geometric.nn import GATv2Conv, GCNConv

from xai_gat_dta.data.dataset import DTADataset, collate_dta
from xai_gat_dta.data.records import DTARecord
from xai_gat_dta.models import build_dta_model
from xai_gat_dta.models.ablations import development_variant
from xai_gat_dta.training.engine import optimizer_for


@pytest.mark.parametrize("variant", ["single-width", "gcn"])
def test_variant_uses_same_fusion_and_can_train(variant):
    cfg = {"hidden": 16, "protein_dim": 12, "heads": 2}
    rows = [
        DTARecord(0, "a", "x", "CCO", "ACDEF", 5.0),
        DTARecord(1, "b", "y", "CCN", "EFGHIKLMNP", 6.3),
    ]
    ds = DTADataset(rows, "gatv2")
    b = collate_dta([ds[0], ds[1]])
    torch.manual_seed(42)
    control = build_dta_model("gatv2", cfg)
    torch.manual_seed(42)
    model = development_variant(variant, cfg)
    for k, v in control.state_dict().items():
        if not k.startswith("filters." if variant == "single-width" else "layers."):
            assert torch.equal(v, model.state_dict()[k])
    if variant == "single-width":
        assert [f.kernel_size for f in model.filters] == [(5,)]
        assert all(isinstance(layer, GATv2Conv) for layer in model.layers)
        assert sum(p.numel() for p in model.parameters()) == sum(
            p.numel() for p in control.parameters()
        )
    else:
        assert all(isinstance(layer.conv, GCNConv) for layer in model.layers)
        assert [f.kernel_size for f in model.filters] == [(3,), (5,), (7,)]
    opt = optimizer_for(model, 5e-4)
    assert isinstance(opt, torch.optim.AdamW)
    p = model(b["graph"], b["protein"], b["protein_mask"])
    assert p.shape == (2,)
    loss = torch.nn.functional.mse_loss(p, b["target"])
    loss.backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters())
    opt.step()
    model.eval()
    single = collate_dta([ds[0]])

    def forward(batch):
        return model(batch["graph"], batch["protein"], batch["protein_mask"])[0]

    torch.testing.assert_close(forward(b), forward(single), rtol=1e-4, atol=1e-5)


def test_invalid_variant_is_rejected():
    with pytest.raises(ValueError, match="single-width"):
        development_variant("both", {})
