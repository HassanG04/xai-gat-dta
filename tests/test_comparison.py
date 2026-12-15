import csv
import json

from xai_gat_dta.comparison import write_comparison


def test_comparison_does_not_fill_missing_results_with_zero(tmp_path):
    root = tmp_path / "results"
    metrics_path = root / "davis" / "gatv2" / "test_predictions.metrics.json"
    metrics_path.parent.mkdir(parents=True)
    metrics_path.write_text(json.dumps({"mse": 2, "rmse": 1.414, "mae": 1.2, "ci": .7,
                                        "pearson": .5, "spearman": .4}), encoding="utf-8")
    output = tmp_path / "comparison"
    result = write_comparison(root, output, ["davis", "kiba"], ["graphdta-gat", "gatv2"])
    with result["csv"].open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    missing = json.loads(result["missing_report"].read_text(encoding="utf-8"))
    assert len(rows) == 1
    assert rows[0]["dataset"] == "davis" and rows[0]["model"] == "gatv2"
    assert all(float(rows[0][metric]) != 0
               for metric in ("mse", "rmse", "mae", "ci", "pearson", "spearman"))
    assert missing["expected_pairs"] == 4
    assert missing["available_pairs"] == 1
    assert len(missing["missing"]) == 3
    assert all("reason" in item and "expected_path" in item for item in missing["missing"])
    assert result["chart"].is_file()


def test_comparison_reports_invalid_json_without_numeric_substitution(tmp_path):
    root = tmp_path / "results"
    path = root / "kiba" / "graphdta-gat" / "test_predictions.metrics.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"rmse": NaN}', encoding="utf-8")
    result = write_comparison(root, tmp_path / "out", ["kiba"], ["graphdta-gat"])
    assert result["rows"] == []
    assert len(result["missing"]) == 1
    assert "invalid metrics file" in result["missing"][0]["reason"]
