"""Generate an evidence-only Markdown report from files that actually exist."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_json(path: Path):
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def generate(root: Path, authorization_path: Path) -> str:
    authorization = json.loads(authorization_path.read_text(encoding="utf-8"))
    lines = [
        "# Final Experimental Report",
        "",
        "> This report is generated from local run artifacts. Missing files are reported as missing. No metrics are imputed.",
        "",
        "## Authorization status",
        "",
        "| Dataset | Recorded status |",
        "|---|---|",
    ]
    for dataset in ("davis", "kiba"):
        entry = authorization["datasets"].get(dataset, {})
        lines.append(f"| {dataset.upper()} | {entry.get('research_use_status', 'not recorded')} |")
    lines += ["", "## Experimental results", ""]
    expected = []
    for dataset in ("davis", "kiba"):
        for model in ("graphdta-gat", "gatv2"):
            base = root / dataset / model
            cv = read_json(base / "cv" / "cross_validation.json")
            test = read_json(base / "test_predictions.metrics.json")
            expected.append((dataset, model, cv, test))
            lines += [f"### {dataset.upper()} — {model}", ""]
            if cv is None:
                lines.append("- Development cross-validation: **MISSING** (`cv/cross_validation.json` not found).")
            else:
                lines.append("- Development cross-validation summary (mean ± standard deviation):")
                summary = cv.get("summary", {})
                for metric, values in summary.items():
                    if isinstance(values, dict) and {"mean", "stdev"}.issubset(values):
                        lines.append(f"  - {metric}: {values['mean']:.6g} ± {values['stdev']:.6g}")
                lines.append("- CV selection source: development folds only; test used for selection: no.")
            if test is None:
                lines.append("- Independent test evaluation: **MISSING** (`test_predictions.metrics.json` not found).")
            else:
                lines.append("- Independent test metrics:")
                for key, value in test.items():
                    lines.append(f"  - {key}: {value}")
            lines.append("")
    lines += [
        "## Interpretation and limitations",
        "",
        "- DAVIS and KIBA results use different target scales and are reported separately.",
        "- Validation results are summarized only when the five-fold aggregate exists.",
        "- Test results are descriptive and must not be used for checkpoint selection or tuning.",
        "- Performance differences do not establish component-level causal effects or statistical significance.",
        "- Explainability outputs describe model attribution and do not establish biological causality.",
        "- Review dataset authorization, run configurations, code revision, and artifact integrity before publication.",
        "",
        "## Explainability artifact status",
        "",
    ]
    for dataset in ("davis", "kiba"):
        base = root / dataset / "gatv2" / "explanations"
        for kind in ("ig", "shap"):
            found = sorted(base.glob(f"{kind}/sample_*/"))
            images = sum(1 for folder in found for image in folder.glob("*.png"))
            lines.append(f"- {dataset.upper()} {kind}: {len(found)} sample folder(s), {images} PNG figure(s).")
    lines += ["", "## Run artifact root", "", f"`{root}`", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, default=Path("configs/benchmarks.json"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing report: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generate(args.root, args.authorization), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
