import copy
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from xai_gat_dta.data.dataset import DTADataset, collate_dta
from xai_gat_dta.data.records import DTARecord
from xai_gat_dta.models import build_dta_model, representation_schema
from xai_gat_dta.training.diagnostics import (
    correct_intercept,
    diagnose,
    error_summary,
    graph_predictions,
    initialize_training_mean,
    pooling_probe,
)


def records():
    return [
        DTARecord(
            i,
            str(i % 3),
            str(i % 2),
            ["CCO", "CCN", "CCC"][i % 3],
            ["ACDEFG", "ACDEFGHIKLM"][i % 2],
            float(5 + i % 4),
        )
        for i in range(12)
    ]


def test_tolerance_counts_both_boundaries_and_signed_bias():
    s = error_summary([0] * 5, [-1, -0.5, 0, 0.5, 2])
    assert s["within_0.5"] == 3
    assert s["within_1.0"] == 4
    assert s["bias"] == pytest.approx(0.2)


def test_pooling_probe_reproducible_and_does_not_change_weights_or_rng():
    ds = DTADataset(records(), "gatv2")
    model = build_dta_model("gatv2", {"hidden": 8, "protein_dim": 8}).eval()
    state = copy.deepcopy(model.state_dict())
    rng = torch.get_rng_state()
    result = pooling_probe(model, ds, repeats=2)
    assert torch.equal(rng, torch.get_rng_state())
    assert result == pooling_probe(model, ds, repeats=2)
    assert all(not m.training for m in model.modules())
    assert all(torch.equal(state[k], v) for k, v in model.state_dict().items())
    assert not model.head._forward_pre_hooks
    assert result["rows"] == len(ds)
    with pytest.raises(ValueError, match="evaluation"):
        pooling_probe(model.train(), ds)


def test_matched_dropout_arms_and_checkpoint_roundtrip(monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    script = Path(__file__).resolve().parents[1] / "scripts/compare_gatv2_dropout.py"
    trial = runpy.run_path(str(script))
    cfg = {"hidden": 8, "protein_dim": 8, "heads": 2, "dropout": 0.2}
    train = records()[:7]
    ds = DTADataset(train, "gatv2")
    batch = collate_dta([ds[0], ds[1]])
    args = batch["graph"], batch["protein"], batch["protein_mask"]
    control, _ = trial["make_arm"]("original", cfg, train, 42)
    assert control.configuration == cfg
    assert "head.5.bias" in control.state_dict()
    for arm, (readout, center) in trial["ARMS"].items():
        model, bias = trial["make_arm"](arm, cfg, train, 42)
        for old, new in zip(control.parameters(), model.parameters(), strict=True):
            if center and new is model.head[-1].bias:
                assert bias == pytest.approx(np.mean([r.affinity for r in train]))
                assert new.item() == pytest.approx(bias)
            else:
                assert torch.equal(old, new)
        if readout:
            assert model.dropout.p == 0 and all(m.dropout == 0 for m in model.layers)
            assert isinstance(model.head[-2], torch.nn.Dropout)
            assert model.head[-2].p == 0.2
            shifts = pooling_probe(model.eval(), ds)["mean_prediction_shift_vs_eval"]
            assert shifts["node_only"] == shifts["max_block_only"] == 0
        model.train()
        torch.nn.functional.mse_loss(model(*args), batch["target"]).backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
        rebuilt = build_dta_model("gatv2", model.configuration)
        rebuilt.load_state_dict(model.state_dict())
        torch.testing.assert_close(rebuilt.eval()(*args), model.eval()(*args))
        direct = graph_predictions(rebuilt, ds)
        np.testing.assert_allclose(direct[:2], model(*args).detach().numpy(), atol=1e-5)


def test_readout_expected_prediction_equals_eval():
    # Exhaust all masks for two hidden units at p=0.5, holding the graph and weights fixed.
    model = build_dta_model("gatv2", {"hidden": 4, "dropout": 0.5, "readout_dropout_only": True})
    ds = DTADataset(records(), "gatv2")
    b = collate_dta([ds[0], ds[1]])
    args = b["graph"], b["protein"], b["protein_mask"]
    expected = model.eval()(*args)
    features = []
    hook = model.head[-2].register_forward_pre_hook(lambda _, inputs: features.append(inputs[0]))
    try:
        model.train()(*args)
    finally:
        hook.remove()
    masks = torch.tensor([[0, 0], [0, 2], [2, 0], [2, 2]])
    average = model.head[-1](features[0] * masks[:, None, :]).mean(0).flatten()
    torch.testing.assert_close(average, expected)


@pytest.mark.parametrize(("y", "p"), [([], []), ([1], [2, 3]), ([np.nan], [1]), ([1], [np.inf])])
def test_bad_observations_fail(y, p):
    with pytest.raises(ValueError):
        error_summary(y, p)


@pytest.mark.parametrize("name", ["graphdta-gat", "gatv2"])
def test_fit_shift_on_training_only(name):
    train = records()[:7]
    val = records()[7:]
    model = build_dta_model(name).cpu().eval()
    changed = copy.deepcopy(model)
    ds = DTADataset(train, representation_schema(name))
    inputs = collate_dta([ds[i] for i in range(len(ds))])
    args = [inputs["graph"], inputs["protein"]]
    if "protein_mask" in inputs:
        args.append(inputs["protein_mask"])
    pred = graph_predictions(model, ds)
    np.testing.assert_allclose(pred, model(*args).detach().numpy(), atol=1e-5)
    expected = np.mean([r.affinity for r in train] - pred)
    validation = DTADataset(val, representation_schema(name))
    raw = graph_predictions(model, validation)
    mse = lambda labels: np.mean((raw - np.asarray([r.affinity for r in labels])) ** 2)
    report = diagnose(model, name, train, val, mse(val))
    shifted = [
        DTARecord(r.sample_index, r.drug_id, r.target_id, r.smiles, r.sequence, r.affinity + 100)
        for r in val
    ]
    result = diagnose(changed, name, train, shifted, mse(shifted))
    assert report["training_offset"] == pytest.approx(expected)
    assert result["training_offset"] == report["training_offset"]
    assert result["corrected_validation"]["rmse"] > 90
    np.testing.assert_allclose(graph_predictions(model, validation), raw + expected, atol=1e-5)
    assert model.training is False
    with pytest.raises(ValueError, match="overlap"):
        diagnose(model, name, train, train, 1.0)
    with pytest.raises(ValueError, match="recorded"):
        diagnose(model, name, train, val, 1e9)


@pytest.mark.parametrize("name", ["graphdta-gat", "gatv2"])
def test_output_bias_initialization_changes_only_intercept(name):
    training = records()[:7]
    model = build_dta_model(name)
    before = copy.deepcopy(model.state_dict())
    with pytest.raises(ValueError, match="dropout"):
        correct_intercept(model, [1], [1])
    mean = initialize_training_mean(model, training)
    assert mean == pytest.approx(np.mean([r.affinity for r in training]))
    changed = [k for k, v in model.state_dict().items() if not torch.equal(v, before[k])]
    assert changed == ["head.5.bias" if name == "gatv2" else "out.bias"]
    assert model.state_dict()[changed[0]].item() == pytest.approx(mean)
    with pytest.raises(ValueError, match="finite"):
        initialize_training_mean(model, [])
