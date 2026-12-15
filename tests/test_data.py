"""Synthetic coverage of sparse ordering, integrity, transforms, leakage and safe exports."""

import csv
import hashlib
import json
import struct
from copy import deepcopy
from zipfile import ZipFile

import numpy as np
import pytest

from xai_gat_dta.data.cli import run
from xai_gat_dta.data.download import acquire
from xai_gat_dta.data.eda import summarize
from xai_gat_dta.data.preprocess import decode, export, legacy_matrix, ordered_entities
from xai_gat_dta.data.splits import check_partition, compare


def synthetic(name="davis"):
    drugs = {"z": "CCO", "a": "OCC", "c": "C"}
    targets = {"t3": "AA", "t2": "AA", "t1": "AX"}
    matrix = np.array([[10, np.nan, 100], [20, np.nan, 40], [5, 2, np.nan]])
    return decode(drugs, targets, matrix, [[3], [0], [4], [1], [2]], [5], name, 6)


def legacy_bytes(matrix):
    """Build the numeric subset of the Python 2 wire format without running a pickle."""

    def small_long(n):
        return bytes((0x8A, 1, n))

    raw = matrix.astype("<f8").tobytes()
    return (
        b"\x80\x02cnumpy.core.multiarray\n_reconstruct\ncnumpy\nndarray\nK\x00\x85U\x01b\x87R(K\x01"
        + small_long(matrix.shape[0])
        + small_long(matrix.shape[1])
        + b"\x86cnumpy\ndtype\nU\x02f8K\x00K\x01\x87R(K\x03U\x01<NNN"
        + b"J\xff\xff\xff\xff" * 2
        + b"K\x00tb\x89T"
        + struct.pack("<I", len(raw))
        + raw
        + b"tb."
    )


def test_observed_ordinals_and_scales():
    b = synthetic()
    assert list(zip(b.rows, b.cols)) == [(0, 0), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]
    assert list(b.drugs) == ["z", "a", "c"]
    assert b.labels[[0, 1]].tolist() == [8, 7]
    np.testing.assert_equal(synthetic("kiba").labels, b.raw)
    np.testing.assert_equal(legacy_matrix(legacy_bytes(b.matrix), (3, 3)), b.matrix)


@pytest.mark.parametrize("body", [b"cos\nsystem\n.", b"N.", b"\x80\x02]."])
def test_unexpected_serialization_rejected(body):
    with pytest.raises(ValueError):
        legacy_matrix(body, (3, 3))


@pytest.mark.parametrize("value", [0, -1, np.inf, -np.inf])
def test_bad_davis_values(value):
    b = synthetic()
    b.matrix[0, 0] = value
    with pytest.raises(ValueError):
        decode(b.drugs, b.targets, b.matrix, b.folds[:5], b.folds[5], "davis", 6)


def test_wrong_shape_and_duplicate_entities():
    b = synthetic()
    with pytest.raises(ValueError, match="shape"):
        decode(b.drugs, b.targets, b.matrix[:2], b.folds[:5], b.folds[5], "kiba", 6)
    with pytest.raises(ValueError, match="Duplicate"):
        ordered_entities([("X", "AA"), ("X", "AB")])


@pytest.mark.parametrize("test", [[0], [6], [-1], [True], [5, 5], [5.0], []])
def test_reject_invalid_split(test):
    with pytest.raises(ValueError):
        check_partition([[0], [1], [2], [3], [4]], test, 6)


def test_partition_coverage_and_number_of_folds():
    with pytest.raises(ValueError, match="coverage"):
        check_partition([[0], [1], [2], [3], [4]], [5], 7)
    with pytest.raises(ValueError, match="five"):
        check_partition([[0], [1], [2], [3]], [4, 5], 6)


@pytest.mark.parametrize("change", ["folds", "labels", "entity_order", "sequence", "raw"])
def test_cross_source_disagreements(change):
    a = synthetic()
    b = deepcopy(a)
    if change == "folds":
        b.folds[0], b.folds[1] = b.folds[1], b.folds[0]
    elif change == "labels":
        b.labels[2] += 1
    elif change == "entity_order":
        b.drugs = dict(reversed(b.drugs.items()))
    elif change == "sequence":
        b.targets["t1"] = "AZ"
    else:
        b.matrix[0, 0] += 1
    with pytest.raises(ValueError, match="disagree"):
        compare(a, b)


def test_eda_excludes_test_labels_and_reports_aliases():
    b = synthetic()
    before = summarize(b)
    b.labels[b.folds[-1]] = 10000
    assert summarize(b) == before
    assert before["development_affinity"]["n"] == 5
    assert before["all_entity_quality"] == {
        "invalid_smiles": 0,
        "duplicate_structure_excess": 1,
        "duplicate_sequence_excess": 1,
        "sequences_with_nonstandard_residues": 1,
    }
    assert len(before["pairwise_entity_overlap"]) == 15


def test_export_is_repeatable_and_test_is_separate(tmp_path):
    b = synthetic()
    export(tmp_path, b, "davis")
    export(tmp_path, b, "davis")
    dest = tmp_path / "data/processed/v1/davis"
    with (dest / "development.csv").open() as file:
        assert [int(row["sample_index"]) for row in csv.DictReader(file)] == [3, 0, 4, 1, 2]
    with (dest / "test.csv").open() as file:
        (row,) = csv.DictReader(file)
        assert (row["sample_index"], row["dev_fold"], row["target_id"]) == ("5", "", "t2")
    np.testing.assert_equal(np.load(dest / "affinity_raw.npy", allow_pickle=False), b.matrix)


def synthetic_archives(root):
    b = synthetic()
    entries = {
        "Y": legacy_bytes(b.matrix),
        "ligands_can.txt": json.dumps(b.drugs).encode(),
        "proteins.txt": json.dumps(b.targets).encode(),
        "folds/test_fold_setting1.txt": json.dumps(b.folds[-1]).encode(),
        "folds/train_fold_setting1.txt": json.dumps(b.folds[:5]).encode(),
    }
    files = {}
    for path, body in entries.items():
        blob = hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest()
        files[path] = {
            "size": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
            "deepdta_blob": blob,
            "graphdta_blob": blob,
        }
    sources = {}
    for name in ["DeepDTA", "GraphDTA"]:
        sources[name] = {"repo": f"synthetic/{name}", "revision": "fixture", "doi": "fixture"}
        stem = f"{name}-fixture"
        with ZipFile(root / f"{stem}.zip", "w") as archive:
            for path, body in entries.items():
                archive.writestr(f"{stem}/data/davis/{path}", body)
    return {
        "repository_access": {
            "repository": "HassanG04/xai-gat-dta",
            "required_visibility": "private",
            "must_verify_before_each_benchmark_access": True,
            "verification_command": "gh repo view HassanG04/xai-gat-dta --json nameWithOwner,isPrivate,url",
        },
        "sources": sources,
        "datasets": {
            "davis": {
                "files": files,
                "expected_shape": [3, 3],
                "expected_observed": 6,
                "doi": "fixture",
                "use_terms": "synthetic",
                "research_use_status": "verified",
                "use_evidence": "generated in test",
                "authorization_record": {
                    "authorization_status": "approved_for_private_repository_use",
                    "approving_authority": "synthetic fixture",
                    "approval_date": "2026-12-14",
                    "email_subject": "synthetic fixture",
                    "approval_statement": "synthetic fixture",
                    "private_repository_condition": "synthetic fixture",
                    "evidence_reference": "synthetic fixture",
                    "covered_bundle_pins": {"DeepDTA": "fixture", "GraphDTA": "fixture"},
                    "project_owner_attestation": {
                        "datasets": ["davis"],
                        "approved_operations": [
                            "private local training",
                            "local development validation",
                            "local fixed-test evaluation",
                            "upload aggregate experimental metrics, plots, and reports to the private repository",
                        ],
                        "not_authorized": [
                            "public dataset redistribution",
                            "public model-weight or checkpoint distribution",
                            "cloud upload",
                            "publication outside the private repository",
                        ],
                    },
                },
            },
        },
    }


def test_pipeline_and_gate(tmp_path, monkeypatch):
    from xai_gat_dta.data import authorization

    monkeypatch.setattr(authorization, "_verify_private_repository", lambda _repo: None)
    cfg = synthetic_archives(tmp_path)
    for action in ["bootstrap", "bootstrap", "audit", "preprocess", "eda"]:
        run(action, tmp_path, cfg, "davis", tmp_path)
    report = json.loads((tmp_path / "reports/data/davis_audit.json").read_text())
    assert report["exact_cross_source_match"] and all(report["file_sha256_equal"].values())


@pytest.mark.parametrize("action", ["bootstrap", "audit", "preprocess", "eda"])
@pytest.mark.parametrize("status,evidence", [
    (None, "upstream fold instructions"),
    ("unresolved", "upstream fold instructions"),
    ("verified", ""),
])
def test_use_gate_precedes_io(tmp_path, action, status, evidence):
    spec = {"use_evidence": evidence}
    if status is not None:
        spec["research_use_status"] = status
    run_config = {"datasets": {"davis": spec}}
    with pytest.raises(ValueError, match="research-use evidence or private repository check failed"):
        run(action, tmp_path, run_config, "davis")
    assert list(tmp_path.iterdir()) == []


def test_corrupt_raw_refused_even_on_retry(tmp_path):
    cfg = synthetic_archives(tmp_path)
    acquire(tmp_path, cfg, "davis", tmp_path)
    raw = tmp_path / "data/raw/DeepDTA/fixture/davis/Y"
    raw.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="validation"):
        acquire(tmp_path, cfg, "davis", tmp_path)
    assert raw.read_bytes() == b"corrupt"


def test_bootstrap_repairs_missing_files_and_reuses_verified_files(tmp_path):
    cfg = synthetic_archives(tmp_path)
    acquire(tmp_path, cfg, "davis", tmp_path)
    source = tmp_path / "data/raw/DeepDTA/fixture/davis"
    retained = source / "Y"
    retained_bytes = retained.read_bytes()
    missing = source / "folds/test_fold_setting1.txt"
    missing.unlink()

    acquire(tmp_path, cfg, "davis", tmp_path)

    assert retained.read_bytes() == retained_bytes
    assert missing.is_file()
    assert json.loads((tmp_path / "reports/data/davis_DeepDTA_manifest.json").read_text())[
        "files"]["folds/test_fold_setting1.txt"]["sha256"] == cfg["datasets"]["davis"]["files"][
            "folds/test_fold_setting1.txt"]["sha256"]


def test_interrupted_download_publishes_no_partial_snapshot_then_retries(tmp_path, monkeypatch):
    from xai_gat_dta.data import download

    cfg = synthetic_archives(tmp_path)

    def interrupted(_url, timeout):
        raise ConnectionError("synthetic interrupted download")

    monkeypatch.setattr(download, "urlopen", interrupted)
    with pytest.raises(ConnectionError, match="interrupted"):
        acquire(tmp_path, cfg, "davis")
    assert not (tmp_path / "data/raw/DeepDTA/fixture/davis").exists()
    assert not (tmp_path / "reports/data/davis_DeepDTA_manifest.json").exists()

    bodies = {}
    for source in cfg["sources"]:
        stem = f"{source}-fixture"
        with ZipFile(tmp_path / f"{stem}.zip") as archive:
            for path in cfg["datasets"]["davis"]["files"]:
                bodies[(source, path)] = archive.read(f"{stem}/data/davis/{path}")

    class Response:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def read(self, _limit):
            return self.body

    def successful(url, timeout):
        source = next(name for name in cfg["sources"] if f"/{name}/" in url)
        path = url.split("/data/davis/", maxsplit=1)[1]
        return Response(bodies[(source, path)])

    monkeypatch.setattr(download, "urlopen", successful)
    acquire(tmp_path, cfg, "davis")
    assert (tmp_path / "data/raw/DeepDTA/fixture/davis/Y").is_file()
    assert (tmp_path / "data/raw/GraphDTA/fixture/davis/Y").is_file()


def test_invalid_smiles_counted_without_row_deletion():
    b = synthetic()
    b.drugs["z"] = "not a smiles"
    assert summarize(b)["all_entity_quality"]["invalid_smiles"] == 1
    assert len(b.rows) == 6
