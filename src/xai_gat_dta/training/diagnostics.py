"""Fold-local diagnostics for the scratch graph regressors. Never read a test partition."""

import math

import numpy as np
import torch
from torch import nn

from ..data.dataset import DTADataset, collate_dta
from ..models import GATv2DTA, GraphDTAGAT, representation_schema


def _output_layer(model):
    if isinstance(model, GraphDTAGAT):
        return model.out
    if isinstance(model, GATv2DTA):
        return model.head[-1]
    raise ValueError("Expected GraphDTA-GAT or GATv2-CNN")


@torch.no_grad()
def initialize_training_mean(model, training):
    """Start the scalar head near the fold's training mean. Keep random feature weights."""
    labels = np.asarray([r.affinity for r in training], dtype=float)
    if not labels.size or not np.isfinite(labels).all():
        raise ValueError("Expected finite training labels")
    mean = float(labels.mean())
    _output_layer(model).bias.fill_(mean)
    return mean


def _errors(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if y.ndim != 1 or y.shape != p.shape or y.size == 0:
        raise ValueError("Expected paired, nonempty prediction vectors")
    errors = p - y
    if not np.isfinite(errors).all():
        raise ValueError("Non-finite error")
    return errors


def error_summary(y, p):
    """Signed bias is predicted minus observed. Tolerances are on the original label scale."""
    e = _errors(y, p)
    return {
        "n": len(e),
        "bias": float(e.mean()),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "mae": float(np.abs(e).mean()),
        "within_0.5": int(np.count_nonzero(np.abs(e) <= 0.5)),
        "within_1.0": int(np.count_nonzero(np.abs(e) <= 1.0)),
    }


@torch.no_grad()
def correct_intercept(model, training_labels, training_predictions):
    """Adjust only the final bias on a private copy of an evaluation-mode checkpoint."""
    if model.training:
        raise ValueError("Disable dropout before estimating an intercept")
    offset = -float(_errors(training_labels, training_predictions).mean())
    _output_layer(model).bias.add_(offset)
    return offset


def _forward(model, ds, indices):
    batch = collate_dta([ds[i] for i in indices])
    args = [batch["graph"], batch["protein"]]
    if "protein_mask" in batch:
        args.append(batch["protein_mask"])
    return model(*args)


@torch.inference_mode()
def graph_predictions(model, ds):
    """CPU eval only. Cache independent drug and target features in memory for this call."""
    if any(module.training for module in model.modules()) or next(model.parameters()).is_cuda:
        raise ValueError("Expected a CPU graph model in evaluation mode")
    if isinstance(model, GraphDTAGAT):
        fusion = model.fc1
        drug_width = model.drug_fc.out_features
        head = nn.Sequential(model.fc1, nn.ReLU(), model.fc2, nn.ReLU(), model.out)
    elif isinstance(model, GATv2DTA):
        fusion = head = model.head
        drug_width = 2 * model.configuration["hidden"]
    else:
        raise TypeError("Caching requires independent graph and protein encoders")

    drugs, targets = {}, {}
    for i, row in enumerate(ds.records):
        drugs.setdefault(row.drug_id, i)
        targets.setdefault(row.target_id, i)
    indices = sorted(set(drugs.values()) | set(targets.values()))
    inputs = []
    hook = fusion.register_forward_pre_hook(lambda _mod, args: inputs.append(args[0]))
    try:
        for start in range(0, len(indices), 16):
            _forward(model, ds, indices[start : start + 16])
    finally:
        hook.remove()
    features = torch.cat(inputs)
    position = {idx: i for i, idx in enumerate(indices)}
    predictions = []
    for start in range(0, len(ds), 512):
        rows = ds.records[start : start + 512]
        d = [position[drugs[row.drug_id]] for row in rows]
        t = [position[targets[row.target_id]] for row in rows]
        z = torch.cat((features[d, :drug_width], features[t, drug_width:]), dim=1)
        predictions.append(head(z).flatten())
    result = torch.cat(predictions)
    # Guard against stale assumptions if either model's fusion or padding behavior changes.
    check = np.linspace(0, len(ds) - 1, min(16, len(ds)), dtype=int).tolist()
    torch.testing.assert_close(result[check], _forward(model, ds, check), rtol=1e-4, atol=1e-4)
    return result.double().numpy()


@torch.inference_mode()
def dropout_probe(model, ds):
    """Hold rows and weights fixed. Separately enable graph attention and other dropout."""
    rng = np.random.default_rng(42)
    indices = rng.choice(len(ds), min(256, len(ds)), replace=False).tolist()
    labels = [ds.records[i].affinity for i in indices]
    layers = model.layers if isinstance(model, GATv2DTA) else [model.gat1, model.gat2]
    results = {}
    with torch.random.fork_rng(devices=[]):
        try:
            for mode in ("eval", "train", "attention_only", "other_only"):
                model.train(mode in ("train", "other_only"))
                for layer in layers:
                    layer.train(mode in ("train", "attention_only"))
                torch.random.default_generator.manual_seed(42)
                p = torch.cat(
                    [_forward(model, ds, indices[i : i + 16]) for i in range(0, len(indices), 16)]
                )
                results[mode] = error_summary(labels, p.numpy())
        finally:
            model.eval()
    return results


@torch.inference_mode()
def pooling_probe(model, ds, repeats=4):
    """Isolate node dropout on fixed CPU rows and swap one pooled block at a time."""
    if not isinstance(model, GATv2DTA) or model.training or next(model.parameters()).is_cuda:
        raise ValueError("Use a CPU GATv2 checkpoint in evaluation mode")
    if repeats < 1:
        raise ValueError("Expected positive repeats")
    indices = np.random.default_rng(42).choice(len(ds), min(128, len(ds)), replace=False)
    labels = torch.tensor([ds.records[i].affinity for i in indices], dtype=torch.float64)
    width = model.configuration["hidden"]
    features = []

    def encode():
        features.clear()
        hook = model.head.register_forward_pre_hook(lambda _, args: features.append(args[0]))
        try:
            for i in range(0, len(indices), 16):
                _forward(model, ds, indices[i : i + 16])
        finally:
            hook.remove()
        return torch.cat(features)

    clean = encode()
    base = model.head(clean).flatten()
    shifts = {"node_only": [], "mean_block_only": [], "max_block_only": [], "head_only": []}
    with torch.random.fork_rng(devices=[]):
        try:
            for i in range(repeats):
                torch.random.default_generator.manual_seed(42 + i)
                model.dropout.train()
                noisy = encode()
                model.dropout.eval()
                shifts["node_only"].append(model.head(noisy).flatten() - base)
                for name, start in (("mean_block_only", 0), ("max_block_only", width)):
                    mixed = clean.clone()
                    mixed[:, start : start + width] = noisy[:, start : start + width]
                    shifts[name].append(model.head(mixed).flatten() - base)
                model.head.train()
                shifts["head_only"].append(model.head(clean).flatten() - base)
                model.head.eval()
        finally:
            model.eval()
    return {
        "rows": len(indices),
        "repeats": repeats,
        "eval_bias": (base - labels).mean().item(),
        "mean_prediction_shift_vs_eval": {
            k: torch.stack(v).double().mean().item() for k, v in shifts.items()
        },
    }


def diagnose(model, name, training, validation, expected_mse):
    """Fit the shift on training rows only. The caller supplies an isolated copy of the model."""
    if {r.sample_index for r in training} & {r.sample_index for r in validation}:
        raise ValueError("Training and validation overlap")
    model.cpu().eval()
    schema = representation_schema(name)
    ds = DTADataset(training, schema)
    y = np.array([r.affinity for r in training])
    p = graph_predictions(model, ds)
    modes = dropout_probe(model, ds)
    extra = {"pooling_probe": pooling_probe(model, ds)} if isinstance(model, GATv2DTA) else {}
    del ds
    valid = DTADataset(validation, schema)
    v = np.array([r.affinity for r in validation])
    raw = graph_predictions(model, valid)
    before = error_summary(v, raw)
    if not math.isclose(before["rmse"], math.sqrt(expected_mse), abs_tol=1e-4):
        raise ValueError("Validation error differs from the recorded checkpoint")
    offset = correct_intercept(model, y, p)
    corrected = graph_predictions(model, valid)
    np.testing.assert_allclose(corrected, raw + offset, rtol=1e-5, atol=1e-5)
    return {
        "mean_baseline": error_summary(v, np.full_like(v, y.mean())),
        "training_eval": error_summary(y, p),
        "validation": before,
        "training_offset": offset,
        "corrected_validation": error_summary(v, corrected),
        "dropout_probe_training_only": modes,
        **extra,
    }
