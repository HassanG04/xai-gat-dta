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
    """Acquire a pinned snapshot without replacing valid local source files.

    Each source is built in a temporary directory. Valid files from an interrupted
    earlier run are reused, missing files are fetched, and a checksum-mismatched
    existing file is left untouched and reported as an error.
    """
    spec = config["datasets"][dataset]
    for source, upstream in config["sources"].items():
        repo, rev = upstream["repo"], upstream["revision"]
        dest = source_path(Path(os.environ.get("XAI_DATA_PARENT", root)), source, rev, dataset)
        dest.parent.mkdir(parents=True, exist_ok=True)
        manifest_path = root / "reports/data" / f"{dataset}_{source}_manifest.json"
        stem = f"{source}-{rev}"
        prior = {}
        if manifest_path.exists():
            prior = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                prior.get("revision") != rev
                or prior.get("source") != repo
                or prior.get("dataset") != dataset
            ):
                raise ValueError(f"Existing manifest conflicts with pinned {source} snapshot")
        file_manifest = {}
        with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
            payload = Path(staging) / "snapshot"
            missing_files = []
            for path, entry in spec["files"].items():
                local_file = dest / path
                if local_file.is_file():
                    body = local_file.read_bytes()
                    digest = verify(body, entry, source)
                    prior_file = prior.get("files", {}).get(path, {})
                    if prior_file and (
                        prior_file.get("sha256") != digest
                        or prior_file.get("bytes") != len(body)
                        or prior_file.get("git_blob") != entry[source.lower() + "_blob"]
                        or prior_file.get("url")
                        != f"https://raw.githubusercontent.com/{repo}/{rev}/data/{dataset}/{path}"
                    ):
                        raise ValueError(
                            f"Existing {source} manifest checksum conflicts for {path}"
                        )
                    file_manifest[path] = prior_file or {
                        "url": f"https://raw.githubusercontent.com/{repo}/{rev}/data/{dataset}/{path}",
                        "transport": "pre-existing local source",
                        "acquired_utc": None,
                        "time_basis": "pre-existing bytes; acquisition time unknown",
                        "bytes": len(body),
                        "sha256": digest,
                        "git_blob": entry[source.lower() + "_blob"],
                    }
                    if prior_file:
                        print(f"{dataset}/{source}: reusing verified {path}")
                    else:
                        print(f"{dataset}/{source}: retaining verified pre-existing {path}")
                    continue
                if local_file.exists():
                    raise ValueError(
                        f"Expected a regular source file but found another path: {local_file}"
                    )
                missing_files.append((path, entry))

            for path, entry in missing_files:
                url = f"https://raw.githubusercontent.com/{repo}/{rev}/data/{dataset}/{path}"
                if archives is None:
                    with urlopen(url, timeout=45) as request:
                        body = request.read(entry["size"] + 1)
                    if len(body) > entry["size"]:
                        raise ValueError(f"Downloaded {source} file exceeds pinned size: {path}")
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
                file_manifest[path] = {
                    "url": url,
                    "transport": transport,
                    "acquired_utc": accessed.isoformat(),
                    "time_basis": "archive mtime" if archives else "HTTP retrieval",
                    "bytes": len(body),
                    "sha256": digest,
                    "git_blob": entry[source.lower() + "_blob"],
                }
            if not dest.exists():
                payload.rename(dest)
            else:
                for path, _entry in missing_files:
                    staged_file = payload / path
                    destination_file = dest / path
                    destination_file.parent.mkdir(parents=True, exist_ok=True)
                    if destination_file.exists():
                        raise ValueError(
                            f"Source file appeared during bootstrap; refusing overwrite: {destination_file}"
                        )
                    os.replace(staged_file, destination_file)

        manifest = {
            "source": repo,
            "revision": rev,
            "dataset": dataset,
            "dataset_doi": spec["doi"],
            "benchmark_doi": upstream["doi"],
            "license": spec.get("bundle_license", "unresolved"),
            "transformation": "unchanged bytes",
            "files": file_manifest,
        }
        write_json(manifest_path, manifest)
