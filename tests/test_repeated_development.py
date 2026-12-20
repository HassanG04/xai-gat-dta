"""Synthetic coverage of fold rotation, matching and refusal of incomplete results."""

import importlib
from pathlib import Path

import pytest


@pytest.fixture
def cv(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    monkeypatch.syspath_prepend(str(Path.cwd() / "scripts"))
    return importlib.import_module("repeated_development")


def test_archive_never_inherits_a_parent_revision(cv, tmp_path, monkeypatch):
    monkeypatch.setattr(cv.gpu, "ROOT", tmp_path)
    assert cv.gpu.study_revision(synthetic=True) is None
    with pytest.raises(RuntimeError, match="authorized Git checkout"):
        cv.gpu.study_revision(synthetic=False)


def test_full_design_and_two_summaries(cv):
    rows = []
    assert len(set(cv.plan())) == 90
    for seed, fold, ds, model in cv.plan():
        rows.append(
            {
                "key": cv.key(seed, fold, ds, model),
                "seed": seed,
                "fold": fold,
                "model": model,
                "dataset": ds,
                **{m: fold + cv.SEEDS.index(seed) for m in cv.METRICS},
            }
        )
    result = cv.aggregate(rows)
    doc = importlib.import_module("report_repeated_cv").render("synthetic", result)
    assert doc.count("Improved GATv2-CNN") == 4
    assert "3.0000 ± 1.0000" in doc and "3.5000 ± 1.0000" in doc
    for name in ("davis/readout-mean", "kiba/attentiondta", "kiba/graphdta-gat"):
        assert result["all_folds"][name]["rmse"]["mean"] == 3
        assert result["all_folds"][name]["rmse"]["seed_sd"] == 1
        assert result["exclude_tuning_fold"][name]["rmse"]["mean"] == 3.5
    for broken in (rows[1:], rows[:-1] + [rows[0]]):
        with pytest.raises(ValueError, match="grid"):
            cv.aggregate(broken)
    rows[0]["fold"] = 4
    with pytest.raises(ValueError, match="identity"):
        cv.aggregate(rows)


def test_development_membership_failure(cv, monkeypatch):
    data, _ = cv.inputs(True)
    calls = []

    def load(root, dataset, fold):
        calls.append((dataset, fold))
        tr, va = data[dataset, fold]
        return tr, va, None

    monkeypatch.setattr(cv, "load_development_fold", load)
    monkeypatch.setattr(
        cv, "read", lambda _: {"ordered_pair_label_sha256": ["x"] * 5, "fold_sizes": [2] * 5}
    )
    cv.inputs(False)
    assert len(set(calls)) == 10
    data["davis", 0][1][0] = data["davis", 1][1][0]
    with pytest.raises(ValueError, match="Repeated"):
        cv.inputs(False)


def test_contact_overlap_and_cosine(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    overlap = importlib.import_module("structural_validation").overlap
    cosine = importlib.import_module("cv_explanations").cosine
    hit = overlap([0.2, -1.0, 0.4, 0.1], {1, 8}, 1)
    assert hit["hits"] == hit["visible"] == 1
    assert hit["precision"] == 1 and hit["recall"] == 0.5 and hit["enrichment"] == 4
    assert overlap([1, 2], {4}, 2)["enrichment"] is None
    with pytest.raises(ValueError):
        overlap([1, float("nan")], {0}, 1)
    assert cosine([0, 0], [1, 2]) is None
    assert cosine([1, 0], [-1, 0]) == -1
    with pytest.raises(ValueError):
        cosine([1, 2], [1])
