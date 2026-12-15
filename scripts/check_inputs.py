"""Validate every development input and exercise one local optimizer step. No scores or weights."""

import argparse
import json
from pathlib import Path

import torch

from xai_gat_dta.data.benchmark import load_development_fold
from xai_gat_dta.data.dataset import DTADataset, collate_dta
from xai_gat_dta.models import build_dta_model, representation_schema
from xai_gat_dta.training.engine import optimizer_for, seed_everything


def check(name):
    train, val, _ = load_development_fold(Path.cwd(), name, 0)
    result = {}
    for model_name in ("graphdta-gat", "attentiondta", "gatv2"):
        seed_everything(42)
        ds = DTADataset(train + val, representation_schema(model_name))
        batch = collate_dta([ds[i] for i in range(4)])
        model = build_dta_model(model_name)
        opt = optimizer_for(model, 5e-5 if model_name == "attentiondta" else 5e-4)
        args = [batch["graph"], batch["protein"]]
        if "protein_mask" in batch:
            args.append(batch["protein_mask"])
        output = model(*args)
        if output.shape != (4,) or not torch.isfinite(output).all():
            raise ValueError("Invalid predictions")
        loss = torch.nn.functional.mse_loss(output, batch["target"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        opt.step()
        result[model_name] = {
            "development_inputs": len(ds),
            "train_only_step": True,
            "unique_drug_ids": len(ds.drugs),
            "unique_target_ids": len(ds.targets),
        }
    return result


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["davis", "kiba", "all"])
    args = parser.parse_args()
    for name in ["davis", "kiba"] if args.dataset == "all" else [args.dataset]:
        info = check(name)
        print(name, info)
        Path(f"reports/data/{name}_inputs.json").write_text(json.dumps(info, indent=2) + "\n")
