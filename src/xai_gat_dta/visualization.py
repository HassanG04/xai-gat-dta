"""Molecular and sequence attribution plots from actual model outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def save_molecule_attributions(smiles: str, atom_scores, path: Path, bond_scores=None) -> None:
    from rdkit import Chem
    from rdkit.Chem import Draw
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Cannot visualize invalid SMILES")
    scores = np.asarray(atom_scores, dtype=float).reshape(-1)
    if len(scores) != mol.GetNumAtoms() or not np.isfinite(scores).all():
        raise ValueError("Atom attribution must be finite and map to each source atom")
    vmax = max(float(np.abs(scores).max()), 1e-12)
    colors = {i: ((1.0, 1 - scores[i] / vmax, 1 - scores[i] / vmax)
                  if scores[i] >= 0 else (1 + scores[i] / vmax, 1 + scores[i] / vmax, 1.0))
              for i in range(len(scores))}
    kwargs = {"highlightAtoms": list(colors), "highlightAtomColors": colors}
    if bond_scores is not None:
        bonds = np.asarray(bond_scores, dtype=float).reshape(-1)
        if len(bonds) != mol.GetNumBonds() or not np.isfinite(bonds).all():
            raise ValueError("Bond attribution must be finite and map to each source bond")
        bmax = max(float(np.abs(bonds).max()), 1e-12)
        kwargs["highlightBonds"] = list(range(len(bonds)))
        kwargs["highlightBondColors"] = {
            i: ((1.0, 1 - score / bmax, 1 - score / bmax) if score >= 0
                else (1 + score / bmax, 1 + score / bmax, 1.0))
            for i, score in enumerate(bonds)
        }
    Draw.MolToFile(mol, str(path), size=(1200, 900),
                   legend="Attribution: red positive, blue negative", **kwargs)


def save_residue_attributions(sequence: str, scores, path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Install requirements-xai.txt for plotting") from exc
    values = np.asarray(scores, dtype=float).reshape(-1)
    if len(values) != len(sequence) or not np.isfinite(values).all():
        raise ValueError("Residue attribution length must match sequence")
    fig, ax = plt.subplots(figsize=(max(10, len(sequence) / 30), 2.8))
    image = ax.imshow(values[None, :], aspect="auto", cmap="coolwarm", vmin=-max(abs(values).max(), 1e-12),
                      vmax=max(abs(values).max(), 1e-12))
    ax.set_yticks([])
    ax.set_xlabel("Residue index (zero-based)")
    fig.colorbar(image, ax=ax, label="Attribution")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_training_curves(history, path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Install requirements-xai.txt for plotting") from exc
    epochs = [row["epoch"] for row in history]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, [row["train_mse"] for row in history], label="Training MSE")
    if all("validation_mse" in row for row in history):
        ax.plot(epochs, [row["validation_mse"] for row in history], label="Validation MSE")
    ax.set(xlabel="Epoch", ylabel="MSE")
    ax.legend()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_prediction_scatter(y_true, y_pred, path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Install requirements-xai.txt for plotting") from exc
    actual, predicted = np.asarray(y_true), np.asarray(y_pred)
    if actual.shape != predicted.shape or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Predictions and labels must be finite arrays of equal shape")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(actual, predicted, alpha=.5, s=12)
    low, high = float(min(actual.min(), predicted.min())), float(max(actual.max(), predicted.max()))
    ax.plot([low, high], [low, high], color="black", linestyle="--")
    ax.set(xlabel="Observed affinity", ylabel="Predicted affinity")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_group_attributions(labels, values, path: Path, *, top_k: int = 30) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Install requirements-xai.txt for plotting") from exc
    scores = np.asarray(values, dtype=float).reshape(-1)
    if len(labels) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Group labels and finite attribution values must align")
    selected = np.argsort(np.abs(scores))[-top_k:]
    fig, ax = plt.subplots(figsize=(8, max(3, .25 * len(selected))))
    colors = ["#c43c39" if scores[i] >= 0 else "#3274a1" for i in selected]
    ax.barh([labels[i] for i in selected], scores[selected], color=colors)
    ax.axvline(0, color="black", linewidth=.7)
    ax.set_xlabel("Grouped SHAP value")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_model_comparison(metrics_by_model: dict[str, dict[str, float]], path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Install requirements-xai.txt for plotting") from exc
    if not metrics_by_model:
        raise ValueError("At least one model metric set is required")
    names = list(metrics_by_model)
    required = ("rmse", "ci")
    if any(any(not np.isfinite(metrics_by_model[name].get(key, np.nan)) for key in required)
           for name in names):
        raise ValueError("Comparison needs finite RMSE and CI for each model")
    x = np.arange(len(names))
    fig, left = plt.subplots(figsize=(7, 4))
    left.bar(x - .18, [metrics_by_model[n]["rmse"] for n in names], .36,
             color="#3274a1", label="RMSE")
    right = left.twinx()
    right.bar(x + .18, [metrics_by_model[n]["ci"] for n in names], .36,
              color="#c43c39", label="Concordance index")
    left.set_xticks(x, names)
    left.set_ylabel("RMSE")
    right.set_ylabel("Concordance index")
    left.set_title("Model comparison on the same evaluation rows")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
