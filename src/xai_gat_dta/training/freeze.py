"""Verify the refit receipt before opening the evaluation split."""

import hashlib
import json

import torch

from ..models import build_dta_model


def frozen_model(path, dataset, name):
    receipt = json.loads((path.parent / "refit_protocol.json").read_text())
    if (
        path.name != "final.pt"
        or receipt.get("protocol") != "setting1-scratch-v2"
        or receipt.get("model") != name
        or receipt.get("dataset") != dataset
        or receipt.get("test_used_for_selection") is not False
        or hashlib.sha256(path.read_bytes()).hexdigest() != receipt.get("sha256")
    ):
        raise ValueError("Missing or inconsistent frozen refit")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = build_dta_model(name, ck["model_config"])
    if (
        ck["model_class"] != type(model).__name__
        or ck["uses_test_for_selection"] is not False
        or ck["epoch"] != receipt["epochs"]
        or ck["seed"] != receipt["seed"]
    ):
        raise ValueError("Inconsistent model provenance")
    model.load_state_dict(ck["model"])
    return model.eval()
