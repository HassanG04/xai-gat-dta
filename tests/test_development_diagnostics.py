import copy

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
