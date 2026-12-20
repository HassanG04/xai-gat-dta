"""Private development only. From scratch, one GPU, six independent model/optimizer pairs."""

import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from html import escape
from itertools import islice
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(ROOT / "scripts"))
from compare_gatv2_dropout import ARMS, make_arm

from xai_gat_dta.data.benchmark import load_development_fold
from xai_gat_dta.data.dataset import DTADataset, collate_dta
from xai_gat_dta.data.records import DTARecord
from xai_gat_dta.models import build_dta_model, representation_schema
from xai_gat_dta.training.engine import _epoch, optimizer_for, seed_everything

HERE = ROOT / "artifacts" / "gpu-dev"
FOLD = 0
MODELS = {"graphdta-gat": "GraphDTA-GAT", "attentiondta": "AttentionDTA", "gatv2": "GATv2-CNN"}
VARIANTS = {
    "readout-mean": "GATv2 · both changes",
    "mean": "GATv2 · mean initialization",
    "readout": "GATv2 · final dropout",
}
references = {}
CFG = json.loads((ROOT / "configs/ai_defaults.json").read_text())
SEED = CFG["seed"]
SYNTHETIC = False
DEVICE = torch.device("cuda:0")
OUT = HERE / "recovered"
BATCH = CFG["batch_size"]
CHUNK = 32
START = time.monotonic()
jobs = []


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def study_revision(*, synthetic: bool) -> str | None:
    """Synthetic archive checks have no Git provenance. Real studies require a checkout."""
    if synthetic:
        return None
    if not (ROOT / ".git").exists():
        raise RuntimeError("Run benchmark experiments from the authorized Git checkout")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    if isinstance(data, str):
        temporary.write_text(data, encoding="utf-8")
    elif path.suffix == ".pt":
        torch.save(data, temporary)
    else:
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    for i in range(12):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if i == 11:
                raise
            time.sleep(0.15)


def verified_references(source, details):
    """Check completed development scores without loading any prior weights."""
    original = json.loads((source / "manifest.json").read_text())
    for k in (
        "scope",
        "config",
        "seed_used",
        "training_folds",
        "validation_fold",
        "splits",
        "torch",
        "device",
    ):
        if details[k] != original[k]:
            raise ValueError(f"Reference study mismatch in {k}")
    report = json.loads((source / "progress.json").read_text())
    if report["state"] != "Development runs complete":
        raise ValueError("Expected a completed reference study")
    scores = {}
    for r in report["runs"]:
        dataset, name = r["dataset"], r["model"]
        path = source / dataset / name
        history = json.loads((path / "history.json").read_text())
        best = min(history, key=lambda h: h["validation_mse"])
        if (
            r["state"] not in {"Completed", "Early stop"}
            or len(history) != r["epochs"]
            or r["best_epoch"] != best["epoch"]
            or not math.isclose(best["validation_rmse"] ** 2, best["validation_mse"], rel_tol=1e-5)
            or sha(path / "best-development.pt") != r["best_checkpoint_sha256"]
        ):
            raise ValueError("Inconsistent reference scores")
        scores.setdefault(dataset, {})[name] = {
            **best,
            "sha256": r["best_checkpoint_sha256"],
            "first_epoch_rmse": history[0]["validation_rmse"],
        }
    if set(scores) != {"davis", "kiba"} or any(
        set(v) != {"graphdta-gat", "attentiondta", "gatv2"} for v in scores.values()
    ):
        raise ValueError("Expected both baselines and original GATv2 on both datasets")
    return scores


def comparison():
    rows, results = "", []
    for job in jobs:
        r = job.row
        if not job.history:
            continue
        best = min(job.history, key=lambda h: h["validation_mse"])
        rmse = best["validation_rmse"]
        delta = {name: rmse - b["validation_rmse"] for name, b in references[r["dataset"]].items()}
        results.append(
            {
                "dataset": r["dataset"],
                "model": r["model"],
                "finished": job.finished,
                "best": best,
                "rmse_difference": delta,
                "first_epoch_rmse": job.history[0]["validation_rmse"],
            }
        )
        rows += (
            f"<tr><td>{r['dataset'].upper()}</td><td>{MODELS[r['model']]}</td>"
            f"<td>{best['epoch']}</td><td>{rmse:.4f}</td>"
            f"<td>{delta['graphdta-gat']:+.4f}</td><td>{delta['attentiondta']:+.4f}</td>"
            f"<td>{delta['gatv2']:+.4f}</td></tr>"
        )
    write(
        OUT / "comparison.json", {"updated_utc": now(), "references": references, "runs": results}
    )
    return (
        "<h2>Best validation RMSE so far</h2><p>Negative differences favor the new model. "
        "References use their best completed epochs. Ongoing results are provisional.</p>"
        "<table><tr><th>Dataset</th><th>Configuration</th><th>Epoch</th><th>RMSE</th>"
        "<th>vs GraphDTA</th><th>vs AttentionDTA</th><th>vs original</th></tr>"
        + rows
        + "</table><a href='comparison.json'>Scores and reference metrics</a>"
    )


def progress(state):
    data = {
        "updated_utc": now(),
        "state": state,
        "process_id": os.getpid(),
        "elapsed_seconds": int(time.monotonic() - START),
        "runs": [job.row for job in jobs],
    }
    write(OUT / "progress.json", data)
    rows = ""
    for r in data["runs"]:
        val = r["validation_rmse"]
        shown = f"{val:.4f}" if val is not None else "—"
        rows += (
            f"<tr><td>{r['dataset'].upper()}</td><td>{MODELS[r['model']]}</td>"
            f"<td>{r['state']}</td><td>{r['epochs']}</td>"
            f"<td>{r['steps']:,}</td><td>{r['seen']:,} / {r['train_count']:,}</td><td>{shown}</td></tr>"
        )
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta http-equiv="refresh" content="12"><title>GPU development runs</title>
    <style>body{{font:17px/1.55 system-ui;background:#f4f8fa;color:#153348;max-width:1080px;margin:6vh auto;padding:0 3%}}
    h1{{letter-spacing:-.04em}}small,b{{color:#00665d}}table{{border-collapse:collapse;width:100%;background:white;font-variant-numeric:tabular-nums}}
    th,td{{padding:12px;text-align:right;border-bottom:1px solid #d3dedf}}th{{background:#11374d;color:#fff;font-size:14px}}
    td:nth-child(-n+3),th:nth-child(-n+3){{text-align:left}}footer{{font-size:15px;margin-top:28px}}a{{color:#00665d}}</style>
    <small>XAI-GAT-DTA &nbsp; / &nbsp; LOCAL DEVELOPMENT &nbsp; / &nbsp; {DEVICE}</small>
    <h1>{escape(state)}</h1><p>Last update <b>{data["updated_utc"]}</b> &nbsp; · &nbsp; Process {os.getpid()} &nbsp; · &nbsp; Elapsed {data["elapsed_seconds"] // 60} min</p>
    <table><tr><th>Dataset</th><th>Regressor</th><th>Stage</th><th>Epochs done</th><th>Updates</th><th>Rows in epoch</th><th>Last val. RMSE</th></tr>{rows}</table>
    {comparison() if references else ""}
    <p>All models start from random weights. The runs take turns on one device. Each update is an optimizer step.
    Validation uses development fold 0. Folds 1–4 supply training rows. The fixed test sets stay sealed.</p>
    <p>Seed {SEED} · Batch {BATCH} · Up to {CFG["epochs"]} epochs per run · Stop after {CFG["patience"]} epochs without lower validation MSE.</p>
    <p>In this folder, create an empty file named <b>PAUSE</b> without an extension to pause at the next turn.
    Rename it to <b>RESUME</b> to continue. A file named <b>STOP</b> ends the run after saving. Recovery files preserve the optimizer and shuffle state. Keep your PC awake and signed in.</p>
    <footer>This page reloads every 12 seconds. If the timestamp stalls, check the process and logs.
    RMSE uses different units for DAVIS and KIBA. These exploratory runs cannot establish paper reproduction or final test performance.
    <br><a href="progress.json">Run details</a> · <a href="manifest.json">Run configuration</a></footer></html>"""
    write(OUT / "index.html", html)


class Job:
    def __init__(self, dataset, name, train, validation, *, report=progress):
        self.report = report
        self.dest = OUT / dataset / name
        self.dest.mkdir(parents=True, exist_ok=True)
        self.key = f"{dataset}/{name}"
        self.history = []
        self.best_weights = None
        self.offset = 0
        self.duration = self.total = 0.0
        self.epoch_shuffle = None
        self.best = math.inf
        self.stale = 0
        self.finished = False
        self.cursor = None
        seed_everything(SEED)
        initial_mean = None
        if name in VARIANTS:
            self.net, initial_mean = make_arm(name, CFG["gatv2"], train, SEED)
            self.net.to(DEVICE)
        else:
            self.net = build_dta_model(name, CFG[name.replace("-", "_")]).to(DEVICE)
        self.lr = CFG["attention_learning_rate" if name == "attentiondta" else "learning_rate"]
        self.opt = optimizer_for(self.net, self.lr)
        self.cpu_rng = torch.get_rng_state()
        self.gpu_rng = None if SYNTHETIC else torch.cuda.get_rng_state(DEVICE)
        # Only deterministic encodings are cached. Sample membership and labels stay separate.
        encoded = DTADataset(
            train + validation, representation_schema("gatv2" if name in VARIANTS else name)
        )
        self.shuffle = torch.Generator().manual_seed(SEED)
        self.train = DataLoader(
            Subset(encoded, range(len(train))),
            batch_size=BATCH,
            shuffle=True,
            generator=self.shuffle,
            collate_fn=collate_dta,
        )
        self.val = DataLoader(
            Subset(encoded, range(len(train), len(encoded))),
            batch_size=BATCH,
            shuffle=False,
            collate_fn=collate_dta,
        )
        self.row = {
            "dataset": dataset,
            "model": name,
            "state": "Ready",
            "epochs": 0,
            "steps": 0,
            "seen": 0,
            "train_count": len(train),
            "validation_count": len(validation),
            "validation_rmse": None,
            "best_epoch": None,
            "learning_rate": self.lr,
            "optimizer": type(self.opt).__name__,
            "device": str(next(self.net.parameters()).device),
            "peak_cuda_mb": 0,
        }
        if name in VARIANTS:
            self.row.update(model_config=self.net.configuration, initial_mean_bias=initial_mean)
        self.initial = next(self.net.parameters()).detach().clone()
        print(now(), self.key, "initialized", self.row, flush=True)

    def save(self):
        write(
            self.dest / "recovery.pt",
            {
                "version": 1,
                "key": self.key,
                "config": CFG,
                "fold": FOLD,
                "model": self.net.state_dict(),
                "opt": self.opt.state_dict(),
                "cpu": self.cpu_rng,
                "gpu": self.gpu_rng,
                "shuffle": self.shuffle.get_state(),
                "epoch_shuffle": self.epoch_shuffle,
                "row": self.row,
                "history": self.history,
                "best": self.best,
                "best_weights": self.best_weights,
                "stale": self.stale,
                "done": self.finished,
                "offset": self.offset if self.cursor is not None else 0,
                "total": self.total,
                "duration": self.duration,
            },
        )

    def restore(self):
        path = self.dest / "recovery.pt"
        if not path.exists():
            return
        data = torch.load(path, map_location="cpu", weights_only=True)
        if (
            data["key"] != self.key
            or data["config"] != CFG
            or data["version"] != 1
            or data["fold"] != FOLD
            or data["row"]["train_count"] != len(self.train.dataset)
            or data["row"]["validation_count"] != len(self.val.dataset)
            or data["row"]["device"] != str(DEVICE)
        ):
            raise ValueError("Incompatible training state")
        self.net.load_state_dict(data["model"])
        self.opt.load_state_dict(data["opt"])
        self.row, self.history = data["row"], data["history"]
        self.cpu_rng, self.gpu_rng = data["cpu"], data["gpu"]
        self.finished, self.stale, self.best = data["done"], data["stale"], data["best"]
        self.best_weights = data["best_weights"]
        self.total, self.duration, self.offset = data["total"], data["duration"], data["offset"]
        self.epoch_shuffle = data["epoch_shuffle"]
        if self.offset:
            self.shuffle.set_state(self.epoch_shuffle)
            self.cursor = iter(self.train)
            # Recreate the exact sampler order without updating weights or replaying dropout.
            for _ in range(self.offset):
                next(self.cursor)
            if not torch.equal(self.shuffle.get_state(), data["shuffle"]):
                raise ValueError("Shuffle reconstruction failed")
        else:
            self.shuffle.set_state(data["shuffle"])
        if self.best_weights is not None:
            self.publish()
        print(now(), self.key, "restored", self.row["steps"], flush=True)

    def publish(self):
        write(self.dest / "history.json", self.history)
        write(
            self.dest / "best-development.pt",
            {
                "model": self.best_weights,
                "epoch": self.row["best_epoch"],
                "validation_mse": self.best,
                "seed": SEED,
                "dataset": self.row["dataset"],
                "architecture": "gatv2" if self.row["model"] in VARIANTS else self.row["model"],
                "variant": self.row["model"] if self.row["model"] in VARIANTS else None,
                "model_config": self.net.configuration,
                "scope": "development only",
                "fold": FOLD,
            },
        )
        if self.finished:
            self.row["best_checkpoint_sha256"] = sha(self.dest / "best-development.pt")

    def advance(self):
        torch.set_rng_state(self.cpu_rng)
        if not SYNTHETIC:
            torch.cuda.set_rng_state(self.gpu_rng, DEVICE)
            torch.cuda.reset_peak_memory_stats(DEVICE)
        r = self.row
        if self.cursor is None:
            self.epoch_shuffle = self.shuffle.get_state()
            self.cursor = iter(self.train)
            self.offset = 0
            self.total = 0.0
            r["seen"] = 0
            self.duration = 0.0
        start = time.monotonic()
        # One short slice per turn. The final partial batch is always included.
        count = min(CHUNK, len(self.train) - self.offset)
        r["state"] = "Training"
        self.report("Training in progress")
        mse, _, actual, _ = _epoch(self.net, islice(self.cursor, count), DEVICE, self.opt)
        if not math.isfinite(mse):
            raise FloatingPointError(self.key)
        if not r["steps"]:
            if torch.equal(self.initial, next(self.net.parameters()).detach()):
                raise RuntimeError("First parameter did not change")
            del self.initial
            print(
                now(), self.key, "verified weight update", count, "batches on", DEVICE, flush=True
            )
        self.total += mse * len(actual)
        self.offset += count
        r["steps"] += count
        r["seen"] += len(actual)
        if not SYNTHETIC:
            r["peak_cuda_mb"] = max(
                r["peak_cuda_mb"], torch.cuda.max_memory_allocated(DEVICE) // 1048576
            )
        self.duration += time.monotonic() - start
        r["state"] = "Waiting"
        if self.offset == len(self.train):
            if r["seen"] != r["train_count"]:
                raise RuntimeError("Incomplete training epoch")
            r["state"] = "Validating"
            self.report("Development validation")
            start = time.monotonic()
            val, metrics, actual, _ = _epoch(self.net, self.val, DEVICE)
            if len(actual) != r["validation_count"] or not math.isfinite(val):
                raise ValueError("Invalid development validation")
            self.duration += time.monotonic() - start
            r["epochs"] += 1
            r["validation_rmse"] = metrics["rmse"]
            r["state"] = "Waiting"
            self.cursor = None
            record = {
                "epoch": r["epochs"],
                "train_mse": self.total / r["train_count"],
                "validation_mse": val,
                "validation_rmse": metrics["rmse"],
                "validation_mae": metrics["mae"],
                "validation_ci": metrics["ci"],
                "validation_r2": metrics["r2"] if math.isfinite(metrics["r2"]) else None,
                "active_seconds": self.duration,
                "utc": now(),
            }
            self.history.append(record)
            if val < self.best:
                self.best = val
                self.stale = 0
                r["best_epoch"] = r["epochs"]
                self.best_weights = copy.deepcopy(
                    {k: v.detach().cpu() for k, v in self.net.state_dict().items()}
                )
            else:
                self.stale += 1
            print(now(), self.key, record, flush=True)
            if self.stale >= CFG["patience"] or r["epochs"] >= CFG["epochs"]:
                self.finished = True
                r["state"] = "Early stop" if self.stale >= CFG["patience"] else "Completed"
        self.cpu_rng = torch.get_rng_state()
        if not SYNTHETIC:
            self.gpu_rng = torch.cuda.get_rng_state(DEVICE)

        if self.cursor is None or self.offset == CHUNK or self.offset % (8 * CHUNK) == 0:
            self.save()
        if self.cursor is None:
            self.publish()


def retain_completed(folder, old, job):
    """Only import a completed run with a matching fold, configuration and weight digest."""
    r = next(
        row
        for row in old["runs"]
        if row["dataset"] == job.row["dataset"] and row["model"] == job.row["model"]
    )
    if r["state"] not in {"Early stop", "Completed"}:
        return False
    source = folder / job.key
    pt = source / "best-development.pt"
    history = json.loads((source / "history.json").read_text())
    best = min(history, key=lambda h: h["validation_mse"])
    if (
        sha(pt) != r["best_checkpoint_sha256"]
        or len(history) != r["epochs"]
        or best["epoch"] != r["best_epoch"]
        or r["epochs"] - r["best_epoch"] < CFG["patience"]
        and r["epochs"] < CFG["epochs"]
    ):
        raise ValueError("Completed job is inconsistent")
    ck = torch.load(pt, map_location="cpu", weights_only=True)
    if (
        ck["epoch"] != best["epoch"]
        or ck["validation_mse"] != best["validation_mse"]
        or ck["seed"] != SEED
        or ck["dataset"] != r["dataset"]
        or ck["architecture"] != r["model"]
        or ck["scope"] != "development only"
        or ck["fold"] != FOLD
    ):
        raise ValueError("Completed checkpoint provenance failed")
    job.net.load_state_dict(ck["model"])
    job.row = dict(r, retained=True)
    job.finished = True
    job.history = history
    write(job.dest / "history.json", history)
    target = job.dest / "best-development.pt"
    if not target.exists():
        with target.open("xb") as fh:
            fh.write(pt.read_bytes())
    if sha(target) != r["best_checkpoint_sha256"]:
        raise ValueError("Completed checkpoint copy failed")
    print(now(), job.key, "preserved completed run", flush=True)
    return True


def run(args):
    global OUT, CHUNK, BATCH, DEVICE, SYNTHETIC, MODELS, references
    if args.gatv2_study:
        MODELS = VARIANTS
    SYNTHETIC = args.check
    if SYNTHETIC:
        DEVICE = torch.device("cpu")
        CFG.update(epochs=2, batch_size=4, patience=2)
        CHUNK, BATCH = 1, 4
    elif (
        not torch.cuda.is_available()
        or "1660 SUPER" not in torch.cuda.get_device_name(0)
        or torch.__version__ != "2.11.0+cu128"
    ):
        raise RuntimeError("Required GTX 1660 SUPER and CUDA build unavailable")
    torch.set_num_threads(2)
    OUT = args.output.resolve()
    if not SYNTHETIC and not OUT.is_relative_to((ROOT / "artifacts").resolve()):
        raise ValueError("Use a local ignored artifacts directory")
    OUT.mkdir(exist_ok=args.resume, parents=True)
    previous = json.loads((OUT / "manifest.json").read_text()) if args.resume else None
    if previous and previous.get("completed_source") != args.retain:
        raise ValueError("Use the same completed run source when resuming")
    lock = (OUT / "active.lock").open("a+b")
    if os.name == "nt":
        import msvcrt

        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    revision = study_revision(synthetic=SYNTHETIC)
    details = {
        "completed_source": args.retain,
        "start_utc": now(),
        "pid": os.getpid(),
        "scope": "synthetic" if SYNTHETIC else "development only",
        "git": revision,
        "runner_sha256": sha(Path(__file__)),
        "config": CFG,
        "device": str(DEVICE),
        "model_names": list(MODELS),
        "seed_used": SEED,
        "training_folds": [1, 2, 3, 4],
        "validation_fold": FOLD,
        "protocol": "Setting 1 exploratory development; no paper comparison or test evaluation",
        "torch": str(torch.__version__),
        "python": sys.version,
        "cuda": torch.version.cuda,
        "gpu": None if SYNTHETIC else torch.cuda.get_device_name(0),
        "batch_turn": CHUNK,
        "splits": {},
    }
    allrows = {}
    try:
        for d in ("davis", "kiba"):
            if SYNTHETIC:
                rows = [
                    DTARecord(
                        i,
                        "d" + str(i % 2),
                        "p" + str(i % 3),
                        ["CCO", "CCN"][i % 2],
                        "ACDEFGHIKLMN" * (i % 3 + 1),
                        5.0 + i * 0.15,
                    )
                    for i in range(12)
                ]
                tr, va = rows[:7], rows[7:]
            else:
                tr, va, _ = load_development_fold(ROOT, d, FOLD)
                audit = json.loads((ROOT / f"reports/data/{d}_audit.json").read_text())
                if [len(tr), len(va)] != {"davis": [20036, 5010], "kiba": [78836, 19709]}[d]:
                    raise ValueError("Unexpected split sizes")
                details["splits"][d] = {
                    "training": len(tr),
                    "validation": len(va),
                    "fold_hashes": audit["ordered_pair_label_sha256"][:5],
                }
            allrows[d] = tr, va
    finally:
        os.environ.pop("GH_TOKEN", None)
    if args.gatv2_study:
        details["development_variants"] = {name: list(ARMS[name]) for name in MODELS}
        details["sources"] = {
            file: sha(ROOT / file)
            for file in (
                "scripts/compare_gatv2_dropout.py",
                "src/xai_gat_dta/models/gatv2_dta.py",
                "src/xai_gat_dta/training/engine.py",
                "src/xai_gat_dta/training/diagnostics.py",
            )
        }
        if args.references:
            references = verified_references(args.references, details)
            details["references"] = references
        if previous and any(
            details.get(k) != previous.get(k)
            for k in ("development_variants", "sources", "references")
        ):
            raise ValueError("Variant study mismatch")
    if previous:
        for k in (
            "runner_sha256",
            "model_names",
            "config",
            "seed_used",
            "device",
            "training_folds",
            "validation_fold",
            "torch",
            "scope",
            "splits",
        ):
            if details[k] != previous[k]:
                raise ValueError(f"Resume mismatch in {k}")
        write(OUT / f"restart-{time.time_ns()}.json", details)
    else:
        write(OUT / "manifest.json", details)
    if args.retain:
        folder = HERE / "development"
        old_config = json.loads((folder / "manifest.json").read_text())
        for k in (
            "config",
            "seed_used",
            "device",
            "training_folds",
            "validation_fold",
            "torch",
            "scope",
            "splits",
        ):
            if details[k] != old_config[k]:
                raise ValueError(f"Prior study mismatch in {k}")
        old = json.loads((folder / "progress.json").read_text())
    for d, partitions in allrows.items():
        for name in MODELS:
            job = Job(d, name, *partitions)
            jobs.append(job)
            if not (args.retain and retain_completed(folder, old, job)) and args.resume:
                job.restore()
            progress("Preparing training inputs")
    while not all(j.finished for j in jobs):
        for j in jobs:
            while (OUT / "PAUSE").exists() and not (OUT / "STOP").exists():
                progress("Paused by request")
                time.sleep(5)
            if (OUT / "STOP").exists():
                for pending in jobs:
                    if not pending.finished:
                        pending.save()
                progress("Stopped by request")
                return
            if not j.finished:
                j.advance()
                if args.check and args.interrupt and j.row["steps"] == 1:
                    print("Synthetic restart test")
                    return
    progress("Development runs complete")
    print(now(), "All six runs finished", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "recovered")
    parser.add_argument(
        "--retain", action="store_true", help="Carry over finished jobs from the original local run"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--interrupt", action="store_true", help="Synthetic recovery test only")
    parser.add_argument("--gatv2-study", action="store_true")
    parser.add_argument("--references", type=Path, help="Completed local baseline study")
    args = parser.parse_args()
    if args.gatv2_study:
        if args.retain or (not args.check and not args.references):
            parser.error("Use --references for comparison only. Do not retain previous weights.")
        if (
            not args.check
            and args.output.resolve().parent != (ROOT / "artifacts/gatv2-study").resolve()
        ):
            parser.error("Use a new directory directly under artifacts/gatv2-study")
    elif args.references:
        parser.error("References are for --gatv2-study only")
    if args.check and args.output == HERE / "recovered":
        parser.error("Choose a separate synthetic output folder")
    run(args)
