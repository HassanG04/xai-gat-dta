"""Synthetic tests for the development evidence summary."""

import importlib
from pathlib import Path

import pytest


@pytest.fixture
def report(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    monkeypatch.syspath_prepend(str(root / "scripts"))
    return importlib.import_module("report_explanations")


def test_ties_residuals_and_missing_cosines(report):
    rows = []
    for i in range(15):
        row = dict.fromkeys(report.FIELDS, 0.0)
        row.update(
            ig_delta=-i,
            top_change=i,
            random_change=2,
            protein_coverage=1.0,
            randomized_cosine=dict.fromkeys(report.VECTORS, None),
        )
        rows.append(row)
    pairs = [dict.fromkeys(report.VECTORS, -0.5) for _ in rows]
    summary = report.aggregate(rows, pairs)
    assert summary["beats_random"] == 12
    assert summary["beats_bottom"] == 14
    assert summary["max_ig"] == 14
    assert summary["ig_delta"] == 7
    assert summary["control_atoms_n"] == 0 and summary["control_atoms"] is None
    assert summary["seeds_shap"] == -0.5
    with pytest.raises(ValueError, match="Incomplete"):
        report.aggregate(rows[:-1], pairs)
    pairs[2]["atoms"] = float("nan")
    with pytest.raises(ValueError, match="Invalid cosine"):
        report.aggregate(rows, pairs)


def test_wrong_source_fails_before_reading_maps(tmp_path, report):
    (tmp_path / "diagnostics.json").write_text('{"sample_index":7,"model":"gatv2"}')
    with pytest.raises(ValueError, match="Wrong attribution"):
        report.inspect(tmp_path, "readout-mean", 8)
    with pytest.raises(ValueError, match="Wrong attribution"):
        report.inspect(tmp_path, "attentiondta", 7)
    with pytest.raises(ValueError, match="Invalid diagnostic"):
        stats = dict.fromkeys(report.FIELDS, 0)
        stats.update(sample_index=7, model="gatv2", prediction=1.0)
        import json

        (tmp_path / "diagnostics.json").write_text(json.dumps(stats))
        report.inspect(tmp_path, "readout-mean", 7)
