"""Small reusable trainer with validation-only checkpoint selection."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .metrics import regression_metrics


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    criterion = nn.MSELoss()
    losses, sample_count, ys, ps = [], 0, [], []
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for batch in loader:
            graph = batch["graph"].to(device)
            target = batch["target"].to(device)
            protein = batch["protein"].to(device)
            if "protein_mask" in batch:
                protein_mask = batch["protein_mask"].to(device)
                prediction = model(graph, protein, protein_mask)
            else:
                prediction = model(graph, protein)
            loss = criterion(prediction, target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            losses.append(float(loss.detach()) * target.shape[0])
            sample_count += target.shape[0]
            ys.extend(target.detach().cpu().tolist())
            ps.extend(prediction.detach().cpu().tolist())
    if sample_count == 0:
        raise ValueError("Training/evaluation loader yielded no batches")
    return float(sum(losses) / sample_count), regression_metrics(ys, ps), ys, ps


def fit(model, train_loader, validation_loader, output_dir: Path, *, epochs=50, patience=8,
        learning_rate=5e-4, seed=17, device=None):
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive")
    seed_everything(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    output_dir.mkdir(parents=True, exist_ok=True)
    history, best, stale = [], float("inf"), 0
    for epoch in range(epochs):
        train_loss, _, _, _ = _epoch(model, train_loader, device, optimizer)
        val_loss, val_metrics, _, _ = _epoch(model, validation_loader, device)
        history.append({"epoch": epoch + 1, "train_mse": train_loss, "validation_mse": val_loss,
                        **{f"validation_{k}": v for k, v in val_metrics.items()}})
        if val_loss < best:
            best, stale = val_loss, 0
            torch.save({"model": model.state_dict(), "epoch": epoch + 1, "validation_mse": best,
                        "seed": seed, "model_class": type(model).__name__,
                        "model_config": getattr(model, "configuration", {}),
                        "optimizer": "Adam", "learning_rate": learning_rate,
                        "selection_metric": "validation_mse"}, output_dir / "best.pt")
        else:
            stale += 1
            if stale >= patience:
                break
    import json
    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    try:
        from xai_gat_dta.visualization import save_training_curves
        save_training_curves(history, output_dir / "loss_curves.png")
    except RuntimeError:
        pass
    best_checkpoint = torch.load(output_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_checkpoint["model"])
    if (hasattr(validation_loader, "dataset") and len(validation_loader.dataset) > 0
            and all(key in validation_loader.dataset[0] for key in ("sample_index", "drug_id", "target_id"))):
        y_true, y_pred, metadata = predict(model, validation_loader, device=device)
        import csv
        (output_dir / "validation_metrics.json").write_text(
            json.dumps(regression_metrics(y_true, y_pred), indent=2), encoding="utf-8")
        with (output_dir / "validation_predictions.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["sample_index", "drug_id", "target_id", "affinity", "prediction"])
            writer.writerows([*row, actual, predicted]
                             for row, actual, predicted in zip(metadata, y_true, y_pred))
    return history


def fit_fixed_epochs(model, train_loader, output_dir: Path, *, epochs: int, learning_rate=5e-4,
                     seed=17, device=None):
    """Final all-development refit with an epoch count fixed from dev-fold validation."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    seed_everything(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    for epoch in range(epochs):
        train_loss, metrics, _, _ = _epoch(model, train_loader, device, optimizer)
        history.append({"epoch": epoch + 1, "train_mse": train_loss, **metrics})
    checkpoint = {"model": model.state_dict(), "epoch": epochs, "seed": seed,
                  "model_class": type(model).__name__, "model_config": getattr(model, "configuration", {}),
                  "optimizer": "Adam", "learning_rate": learning_rate,
                  "selection_metric": "median_best_epoch_from_dev_cv", "uses_test_for_selection": False}
    torch.save(checkpoint, output_dir / "final.pt")
    import json
    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    from xai_gat_dta.visualization import save_training_curves
    save_training_curves(history, output_dir / "loss_curves.png")
    return history


@torch.inference_mode()
def predict(model, loader, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device).eval()
    y, p, metadata = [], [], []
    for batch in loader:
        graph = batch["graph"].to(device)
        protein = batch["protein"].to(device)
        if "protein_mask" in batch:
            output = model(graph, protein, batch["protein_mask"].to(device))
        else:
            output = model(graph, protein)
        y.extend(batch["target"].tolist())
        p.extend(output.cpu().tolist())
        metadata.extend(zip(batch["sample_index"].tolist(), batch["drug_id"], batch["target_id"]))
    return y, p, metadata
