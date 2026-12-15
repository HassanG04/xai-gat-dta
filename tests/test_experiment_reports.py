import json
from pathlib import Path

import torch

from scripts.aggregate_cv import aggregate
from scripts.generate_experimental_report import generate


def test_aggregate_cv_uses_all_five_fold_outputs(tmp_path):
    for fold in range(5):
        directory = tmp_path / f"fold_{fold}"
        directory.mkdir()
        (directory / "validation_metrics.json").write_text(
            json.dumps({"mse": float(fold + 1), "rmse": float(fold + 2)}), encoding="utf-8"
        )
        torch.save({"epoch": fold + 1}, directory / "best.pt")

    result = aggregate(tmp_path)

    assert len(result["validation_folds"]) == 5
    assert result["summary"]["mse"] == {"mean": 3.0, "stdev": 1.5811388300841898}
    assert result["summary"]["best_epoch"]["median"] == 3
    assert result["test_used_for_selection"] is False


def test_aggregate_cv_rejects_missing_fold(tmp_path):
    try:
        aggregate(tmp_path)
    except FileNotFoundError as error:
        assert "Fold 0 is incomplete" in str(error)
    else:
        raise AssertionError("An incomplete fold set must not be aggregated")


def test_report_marks_absent_experiments_missing(tmp_path):
    authorization = json.loads(Path("configs/benchmarks.json").read_text(encoding="utf-8"))
    authorization_path = tmp_path / "benchmarks.json"
    authorization_path.write_text(json.dumps(authorization), encoding="utf-8")

    report = generate(tmp_path / "no_results", authorization_path)

    assert "DAVIS | verified" in report
    assert "KIBA | verified" in report
    assert report.count("**MISSING**") == 8
    assert "No metrics are imputed" in report
