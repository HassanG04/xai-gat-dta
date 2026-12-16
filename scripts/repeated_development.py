"""Resumable local Setting 1 development CV. No refit or fixed-test stage."""

import argparse
import gc
import itertools
import json
import math
import os
import statistics
import subprocess
import time
from pathlib import Path

import development_gpu as gpu
import torch

from xai_gat_dta.data.benchmark import load_development_fold
from xai_gat_dta.data.records import DTARecord

ROOT = gpu.ROOT
DATASETS = ("davis", "kiba")
MODELS = ("readout-mean", "graphdta-gat", "attentiondta")
SEEDS = (42, 123, 2026)
FOLDS = (1, 2, 3, 4, 0)
METRICS = ("rmse", "mse", "mae", "ci", "r2")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan():
    return list(itertools.product(SEEDS, FOLDS, DATASETS, MODELS))


def key(seed, fold, dataset, model):
    return f"seed-{seed}/fold-{fold}/{dataset}/{model}"


def aggregate(rows):
    """Only summarize complete paired grids. Macro-average folds, then summarize seeds."""
    if len(rows) != len(plan()) or {r["key"] for r in rows} != {key(*p) for p in plan()}:
        raise ValueError("Incomplete or duplicate CV grid")
    table = {}
    for r in rows:
        if r["key"] != key(r["seed"], r["fold"], r["dataset"], r["model"]):
            raise ValueError("Cell identity mismatch")
        if not all(math.isfinite(r[m]) for m in METRICS):
            raise ValueError("Nonfinite result")
        table[r["key"]] = r
    result = {}
    for label, folds in (("all_folds", FOLDS), ("exclude_tuning_fold", FOLDS[:-1])):
        section = {}
        for d, model in itertools.product(DATASETS, MODELS):
            scores = {}
            for metric in METRICS:
                values = [
                    statistics.mean(table[key(seed, f, d, model)][metric] for f in folds)
                    for seed in SEEDS
                ]
                scores[metric] = {
                    "mean": statistics.mean(values),
                    "seed_sd": statistics.stdev(values),
                    "by_seed": dict(zip(SEEDS, values)),
                }
            section[f"{d}/{model}"] = scores
        result[label] = section
    return result


def inputs(check):
    data, splits = {}, {}
    try:
        for d in DATASETS:
            if not check:
                audit = read(ROOT / f"reports/data/{d}_audit.json")
                splits[d] = {
                    "hashes": audit["ordered_pair_label_sha256"][:5],
                    "sizes": audit["fold_sizes"][:5],
                }
            for f in FOLDS:
                if check:
                    rows = [
                        DTARecord(i, "d", "p", "CCO", "ACDEFGHIKLMN", 5 + i / 10) for i in range(10)
                    ]
                    tr, va = (
                        [r for r in rows if r.sample_index % 5 != f],
                        [r for r in rows if r.sample_index % 5 == f],
                    )
                else:
                    tr, va, _ = load_development_fold(ROOT, d, f)
                    sizes = splits[d]["sizes"]
                    if len(va) != sizes[f] or len(tr) + len(va) != sum(sizes):
                        raise ValueError("Unexpected fold sizes")
                data[d, f] = tr, va
            ids = [r.sample_index for f in FOLDS for r in data[d, f][1]]
            if len(ids) != len(set(ids)):
                raise ValueError("Repeated validation records")
            for f in FOLDS:
                tr, va = data[d, f]
                if {r.sample_index for r in tr} != set(ids) - {r.sample_index for r in va}:
                    raise ValueError("Training membership mismatch")
    finally:
        os.environ.pop("GH_TOKEN", None)
    return data, splits


def verify(dest, params, n, config):
    seed, fold, dataset, model = params
    receipt = read(dest / "complete.json")
    if any(
        receipt[k] != v
        for k, v in {
            "key": key(*params),
            "seed": seed,
            "fold": fold,
            "dataset": dataset,
            "model": model,
            "validation_count": n,
        }.items()
    ):
        raise ValueError("Receipt mismatch")
    path = dest / "best-development.pt"
    if (
        gpu.sha(path) != receipt["sha256"]
        or gpu.sha(dest / "history.json") != receipt["history_sha256"]
    ):
        raise ValueError("CV file digest mismatch")
    history = read(dest / "history.json")
    best = min(history, key=lambda r: r["validation_mse"])
    if (
        len(history) != receipt["epochs"]
        or len(history) > config["epochs"]
        or (len(history) < config["epochs"] and len(history) - best["epoch"] < config["patience"])
        or receipt["epoch"] != best["epoch"]
        or any(receipt[m] != best["validation_" + m] for m in METRICS)
    ):
        raise ValueError("Invalid development selection")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    variant = model == "readout-mean"
    if (
        ck["seed"] != seed
        or ck["fold"] != fold
        or ck["dataset"] != dataset
        or ck["architecture"] != ("gatv2" if variant else model)
        or ck["variant"] != ("readout-mean" if variant else None)
        or ck["scope"] != "development only"
        or ck["epoch"] != best["epoch"]
        or ck["validation_mse"] != receipt["mse"]
        or (variant and not ck["model_config"]["readout_dropout_only"])
    ):
        raise ValueError("Mismatched checkpoint")
    return receipt


def publish(root, status, complete, active):
    rows = [dict(j.row, seed=gpu.SEED, fold=gpu.FOLD) for j in active if not j.finished]
    stamp = gpu.now()
    gpu.write(
        root / "progress.json",
        {
            "state": status,
            "updated_utc": stamp,
            "process_id": os.getpid(),
            "completed": len(complete),
            "total": len(plan()),
            "active": rows,
        },
    )
    lines = ""
    for row in rows:
        rmse = row["validation_rmse"]
        score = "—" if rmse is None else f"{rmse:.4f}"
        lines += f"<tr><td>{row['dataset'].upper()}</td><td>{row['model']}</td><td>{row['seed']}</td><td>{row['fold']}</td><td>{row['epochs']}</td><td>{row['steps']:,}</td><td>{score}</td></tr>"
    done = "".join(
        f"<tr><td>{r['dataset'].upper()}</td><td>{r['model']}</td><td>{r['seed']}</td><td>{r['fold']}</td><td>{r['epoch']}</td><td>{r['rmse']:.4f}</td><td>{r['mae']:.4f}</td></tr>"
        for r in reversed(complete)
    )
    gpu.write(
        root / "index.html",
        f"""<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="20">
    <title>Development cross-validation</title><style>body{{font:16px/1.6 system-ui;color:#143047;background:#f2f6fa;margin:4% auto;width:90%;max-width:1050px}}
    th,td{{padding:7px 10px;text-align:right}}td:nth-child(-n+2),th:nth-child(-n+2){{text-align:left}}
    table{{background:white;width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}th{{background:#103754;color:white}}progress{{width:100%;accent-color:teal}}</style>
    <h1>Development CV · {len(complete)} / {len(plan())} complete</h1><progress max="{len(plan())}" value="{len(complete)}"></progress>
    <p>{status} · {stamp} · PID {os.getpid()} · {gpu.DEVICE}</p>
    <p>Readout-mean is the improved GATv2-CNN. Lower validation RMSE is better within each dataset.
    Fold 0 informed model design. Fixed tests stay sealed.</p>
    <table><tr><th>Dataset</th><th>Model</th><th>Seed</th><th>Fold</th><th>Epochs</th><th>Steps</th><th>Latest RMSE</th></tr>{lines}</table>
    <h2>Verified checkpoints</h2><table><tr><th>Dataset</th><th>Model</th><th>Seed</th><th>Fold</th><th>Best epoch</th><th>RMSE</th><th>MAE</th></tr>{done}</table>""",
    )


def run(root, resume, check):
    if check:
        gpu.SYNTHETIC, gpu.DEVICE, gpu.CHUNK, gpu.BATCH = True, torch.device("cpu"), 1, 4
        gpu.CFG.update(epochs=1, patience=1, batch_size=4)
    elif (
        not torch.cuda.is_available()
        or "1660 SUPER" not in torch.cuda.get_device_name(0)
        or torch.__version__ != "2.11.0+cu128"
    ):
        raise RuntimeError("Expected local GTX 1660 SUPER and pinned CUDA build")
    torch.set_num_threads(2)
    data, splits = inputs(check)
    files = [
        Path(__file__),
        ROOT / "scripts/development_gpu.py",
        ROOT / "scripts/compare_gatv2_dropout.py",
        *sorted((ROOT / "src/xai_gat_dta").rglob("*.py")),
    ]
    manifest = {
        "scope": "synthetic" if check else "development only",
        "splits": splits,
        "config": dict(gpu.CFG),
        "seeds": SEEDS,
        "folds": FOLDS,
        "models": MODELS,
        "torch": str(torch.__version__),
        "gpu": None if check else torch.cuda.get_device_name(0),
        "sources": {str(p.resolve().relative_to(ROOT)): gpu.sha(p) for p in files},
        "selection": "minimum validation MSE",
        "tuning_fold": 0,
    }
    if resume:
        old = read(root / "manifest.json")
        if old["study"] != json.loads(json.dumps(manifest)):
            raise ValueError("CV source, device, config or membership changed")
    else:
        gpu.write(
            root / "manifest.json",
            {
                "study": manifest,
                "started": gpu.now(),
                "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            },
        )
    complete, active = [], []

    def status(message):
        publish(root, message, complete, active)

    for seed, fold in itertools.product(SEEDS, FOLDS):
        gpu.OUT = root / f"seed-{seed}" / f"fold-{fold}"
        gpu.SEED = gpu.CFG["seed"] = seed
        gpu.FOLD = fold
        for d, name in itertools.product(DATASETS, MODELS):
            params = (seed, fold, d, name)
            path = root / key(*params)
            tr, va = data[d, fold]
            if (path / "complete.json").exists():
                complete.append(verify(path, params, len(va), gpu.CFG))
                continue
            status("Preparing inputs")
            job = gpu.Job(d, name, tr, va, report=status)
            if resume:
                job.restore()
            active.append(job)
        while active:
            for job in active.copy():
                while (root / "PAUSE").exists() and not (root / "STOP").exists():
                    status("Paused")
                    time.sleep(10)
                if (root / "STOP").exists():
                    for pending in active:
                        pending.save()
                    status("Stopped by request")
                    return
                if not job.finished:
                    job.advance()
                if job.finished:
                    r = job.row
                    params = (seed, fold, r["dataset"], r["model"])
                    best = min(job.history, key=lambda h: h["validation_mse"])
                    receipt = dict(
                        key=key(*params),
                        dataset=r["dataset"],
                        model=r["model"],
                        seed=seed,
                        fold=fold,
                        epochs=r["epochs"],
                        epoch=best["epoch"],
                        validation_count=r["validation_count"],
                        sha256=r["best_checkpoint_sha256"],
                        history_sha256=gpu.sha(job.dest / "history.json"),
                        **{m: best["validation_" + m] for m in METRICS},
                    )
                    gpu.write(job.dest / "complete.json", receipt)
                    complete.append(verify(job.dest, params, r["validation_count"], gpu.CFG))
                    active.remove(job)
                    gpu.write(root / "completed.json", complete)
                    status("Verified checkpoint")
        job = None
        gc.collect()
    verified = [verify(root / key(*p), p, len(data[p[2], p[1]][1]), gpu.CFG) for p in plan()]
    gpu.write(root / "completed.json", verified)
    gpu.write(root / "summary.json", aggregate(verified))
    status("Development CV complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    if not args.check and root.parent != (ROOT / "artifacts").resolve():
        parser.error("Provide a new study directory directly below artifacts/")
    if args.resume and not (root / "manifest.json").is_file():
        parser.error("Missing original manifest")
    root.mkdir(exist_ok=args.resume, parents=True)
    with (root / "active.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(root, args.resume, args.check)
        except Exception as exc:
            gpu.write(root / "failure.json", {"utc": gpu.now(), "error": type(exc).__name__})
            raise
