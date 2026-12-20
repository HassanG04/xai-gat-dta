"""Exercise the actual CPU fallback for a power failure after the first mini-batch."""

import json
import runpy
import sys
from pathlib import Path

import torch


def test_cpu_recovery_matches_continuous_training(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(sys, "path", sys.path.copy())

    def launch(folder, *extra):
        script = str(root / "scripts/development_gpu.py")
        monkeypatch.setattr(sys, "argv", [script, "--check", "--output", str(folder), *extra])
        runpy.run_path(script, run_name="__main__")

    control = tmp_path / "control"
    interrupted = tmp_path / "interrupted"
    launch(control)
    manifest = json.loads((control / "manifest.json").read_text())
    assert manifest["scope"] == "synthetic" and manifest["git"] is None
    launch(interrupted, "--interrupt")
    states = list(interrupted.glob("*/*/recovery.pt"))
    assert len(states) == 1
    first = torch.load(states[0], map_location="cpu", weights_only=True)
    assert first["offset"] == 1 and first["row"]["epochs"] == 0
    launch(interrupted, "--resume")
    paths = list(control.glob("*/*/recovery.pt"))
    assert len(paths) == 6
    for path in paths:
        a = torch.load(path, map_location="cpu", weights_only=True)
        b = torch.load(
            interrupted / path.relative_to(control), map_location="cpu", weights_only=True
        )
        assert a["done"] and b["done"]
        assert a["best"] == b["best"]
        assert a["row"]["steps"] == b["row"]["steps"] == 4
        for k, v in a["model"].items():
            assert torch.equal(v, b["model"][k])
    assert (
        json.loads((interrupted / "progress.json").read_text())["state"]
        == "Development runs complete"
    )


def test_scratch_variants_compare_with_completed_references(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    script = str(root / "scripts/development_gpu.py")

    def launch(folder, *flags):
        monkeypatch.setattr(sys, "argv", [script, "--check", "--output", str(folder), *flags])
        runpy.run_path(script, run_name="__main__")

    ref, dest = tmp_path / "ref", tmp_path / "study"
    launch(ref)
    flags = ("--gatv2-study", "--references", str(ref))
    launch(dest, *flags, "--interrupt")
    launch(dest, *flags, "--resume")
    scores = json.loads((dest / "comparison.json").read_text())
    assert len(scores["runs"]) == 6
    for row in scores["runs"]:
        assert row["finished"]
        name = row["model"]
        checkpoint = torch.load(
            dest / row["dataset"] / name / "best-development.pt",
            map_location="cpu",
            weights_only=True,
        )
        assert checkpoint["architecture"] == "gatv2" and checkpoint["variant"] == name
        assert checkpoint["model_config"].get("readout_dropout_only", False) == ("readout" in name)
        assert set(row["rmse_difference"]) == {"attentiondta", "graphdta-gat", "gatv2"}
        for key, delta in row["rmse_difference"].items():
            other = scores["references"][row["dataset"]][key]
            assert delta == row["best"]["validation_rmse"] - other["validation_rmse"]
