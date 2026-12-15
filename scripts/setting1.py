"""Run matched Setting 1 experiments in explicit stages. Never auto-evaluate."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from xai_gat_dta.training.freeze import frozen_model
from xai_gat_dta.training.protocols import SEEDS


def verify_all_refits(root, dataset, models, seeds, cfg):
    """Verify the full matched set before allowing the first test read."""
    for seed in seeds:
        for name in models:
            folder = Path(root) / dataset / str(seed) / name
            if json.loads((folder / "settings.json").read_text()) != dict(cfg, seed=seed):
                raise ValueError("Experiment settings changed")
            receipt = json.loads((folder / "refit/refit_protocol.json").read_text())
            if receipt.get("seed") != seed or receipt.get("settings") != dict(cfg, seed=seed):
                raise ValueError("Wrong seed or settings in refit receipt")
            frozen_model(folder / "refit/final.pt", dataset, name)


def run(dataset, stage, root, *, seeds=SEEDS, models=("graphdta-gat", "gatv2"), settings=None):
    if stage not in {"cv", "refit", "test"}:
        raise ValueError("Unknown experiment stage")
    cfg = (
        json.loads(Path("configs/experiment_full.json").read_text())
        if settings is None
        else settings
    )
    if stage == "test":
        verify_all_refits(root, dataset, models, seeds, cfg)
    env = dict(os.environ, MPLBACKEND="Agg")
    for seed in seeds:
        for name in models:
            folder = Path(root) / dataset / str(seed) / name
            folder.mkdir(parents=True, exist_ok=True)
            config = folder / "settings.json"
            expected = dict(cfg, seed=seed)
            if config.exists() and json.loads(config.read_text()) != expected:
                raise ValueError("Experiment settings changed")
            if not config.exists():
                if stage != "cv":
                    raise ValueError("Missing development configuration")
                config.write_text(json.dumps(expected, indent=2))

            def invoke(script, *args, name=name):
                subprocess.run(
                    [sys.executable, f"scripts/{script}.py", dataset, "--model", name, *args],
                    env=env,
                    check=True,
                )

            if stage == "cv":
                invoke("run_cv", "--config", config, "--output-root", folder / "cv")
            elif stage == "refit":
                invoke(
                    "refit",
                    "--config",
                    config,
                    "--cv-root",
                    folder / "cv",
                    "--output",
                    folder / "refit",
                )
            else:
                invoke(
                    "evaluate",
                    "--checkpoint",
                    folder / "refit/final.pt",
                    "--output",
                    folder / "test.csv",
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["davis", "kiba"])
    parser.add_argument("stage", choices=["cv", "refit", "test"])
    run(**vars(parser.parse_args()), root="artifacts/setting1")
