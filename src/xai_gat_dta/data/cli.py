"""Entry points for acquisition, the identity audit and governed dataset processing."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from zipfile import BadZipFile

from .authorization import require_benchmark_authorization
from .download import acquire, source_path, write_json
from .eda import summarize
from .preprocess import export, load
from .splits import compare


def run(command: str, root: Path, cfg: dict, name: str, archives: Path | None = None) -> None:
    spec = cfg["datasets"][name]
    try:
        require_benchmark_authorization(root, name, config=cfg)
    except PermissionError as exc:
        raise ValueError(
            f"local research-use evidence or private repository check failed: {exc}"
        ) from exc
    if command == "bootstrap":
        acquire(root, cfg, name, archives)
        print(f"{name}: verified both five-file source snapshots")
        return
    parent = Path(os.environ.get("XAI_DATA_PARENT", root))
    deep = load(parent, cfg, name, "DeepDTA")
    graph = load(parent, cfg, name, "GraphDTA")
    report = compare(deep, graph)
    folders = [
        source_path(parent, src, pin["revision"], name) for src, pin in cfg["sources"].items()
    ]
    report["file_sha256_equal"] = {
        path: len({hashlib.sha256((folder / path).read_bytes()).digest() for folder in folders})
        == 1
        for path in spec["files"]
    }
    report["revisions"] = {k: v["revision"] for k, v in cfg["sources"].items()}
    if command == "audit":
        write_json(root / f"reports/data/{name}_audit.json", report)
        print(f"{name}: {report['observed']} observed; fold sizes {report['fold_sizes']}")
        return
    if command == "preprocess":
        export(parent, deep, name)
    elif command == "eda":
        stats = summarize(deep)
        write_json(root / f"reports/data/{name}_eda.json", stats)
        if stats["all_entity_quality"]["invalid_smiles"]:
            raise ValueError(f"{name}: invalid SMILES; inspect aggregate report before modelling")
    else:
        raise ValueError("Unknown operation")
    print(f"{name}: {command} complete")


def main(command: str) -> None:
    parser = argparse.ArgumentParser(description=f"Setting 1 {command}")
    parser.add_argument("--dataset", choices=("davis", "kiba", "all"), default="all")
    if command == "bootstrap":
        parser.add_argument(
            "--archive-dir", type=Path, help="directory holding the two official revision ZIPs"
        )
    args = parser.parse_args()
    root = Path.cwd()
    config = json.loads((root / "configs/benchmarks.json").read_text())
    failures = []
    for name in config["datasets"] if args.dataset == "all" else [args.dataset]:
        try:
            run(command, root, config, name, getattr(args, "archive_dir", None))
        except (OSError, ValueError, KeyError, BadZipFile) as exc:
            failures.append(f"{name}: {exc}")
    if failures:
        parser.exit(1, "\n".join(failures) + "\n")
