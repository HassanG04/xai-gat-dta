"""Acquire and authenticate only the ten allowlisted upstream paths at pinned commits."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


def write_json(path: Path, document: object) -> None:
    """Atomically publish a complete, portable JSON document."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temp = Path(out.name)
        out.write((json.dumps(document, indent=2, allow_nan=False) + "\n").encode())
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def verify(body: bytes, entry: dict, source: str) -> str:
    """Check the Git object, independent SHA-256 pin, and expected length."""
    blob = hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest()
    digest = hashlib.sha256(body).hexdigest()
    if (len(body), blob, digest) != (
        entry["size"],
        entry[source.lower() + "_blob"],
        entry["sha256"],
    ):
        raise ValueError(f"{source} file failed size or digest validation")
    return digest


def source_path(root: Path, source: str, revision: str, dataset: str) -> Path:
    return root / "data/raw" / source / revision / dataset


def acquire(root: Path, config: dict, dataset: str, archives: Path | None = None) -> None:
    """Stage whole snapshots. Refuse conflicting existing data, including on retries."""
    spec = config["datasets"][dataset]
    for source, upstream in config["sources"].items():
        repo, rev = upstream["repo"], upstream["revision"]
        dest = source_path(root, source, rev, dataset)
        dest.parent.mkdir(parents=True, exist_ok=True)
        manifest_path = root / "reports/data" / f"{dataset}_{source}_manifest.json"
        if dest.exists() and manifest_path.exists():
            prior = json.loads(manifest_path.read_text())
            for path, entry in spec["files"].items():
                digest = verify((dest / path).read_bytes(), entry, source)
                if prior["files"][path]["sha256"] != digest or prior["revision"] != rev:
                    raise ValueError("Existing manifest conflicts with source pin")
            continue
        stem = f"{source}-{rev}"
        with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
            payload = Path(staging) / "snapshot"
            manifest = {}
            for path, entry in spec["files"].items():
                url = f"https://raw.githubusercontent.com/{repo}/{rev}/data/{dataset}/{path}"
                if archives is None:
                    with urlopen(url, timeout=45) as request:
                        body = request.read(entry["size"] + 1)
                    accessed = datetime.now(UTC)
                    transport = url
                else:
                    archive = archives / f"{stem}.zip"
                    with ZipFile(archive) as archive_file:
                        archived_path = f"{stem}/data/{dataset}/{path}"
                        if archive_file.getinfo(archived_path).file_size != entry["size"]:
                            raise ValueError("Archive entry size mismatch")
                        body = archive_file.read(archived_path)
                    accessed = datetime.fromtimestamp(archive.stat().st_mtime, UTC)
                    transport = f"https://github.com/{repo}/archive/{rev}.zip"
                digest = verify(body, entry, source)
                file = payload / path
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(body)
                manifest[path] = {
                    "url": url,
                    "transport": transport,
                    "acquired_utc": accessed.isoformat(),
                    "time_basis": "archive mtime" if archives else "HTTP retrieval",
                    "bytes": len(body),
                    "sha256": digest,
                    "git_blob": entry[source.lower() + "_blob"],
                }
            if dest.exists():
                for path, entry in spec["files"].items():
                    verify((dest / path).read_bytes(), entry, source)
            else:
                payload.rename(dest)
            write_json(
                manifest_path,
                {
                    "source": repo,
                    "revision": rev,
                    "dataset": dataset,
                    "dataset_doi": spec["doi"],
                    "benchmark_doi": upstream["doi"],
                    "license": spec.get("bundle_license", "unresolved"),
                    "transformation": "unchanged bytes",
                    "files": manifest,
                },
            )
