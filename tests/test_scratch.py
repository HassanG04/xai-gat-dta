import hashlib
import json

import pytest
import torch
from torch.utils.data import DataLoader

from xai_gat_dta.data import benchmark
from xai_gat_dta.data.collisions import collision_report
from xai_gat_dta.data.dataset import ATT_SMILES, DTADataset, DTARecord, collate_dta
from xai_gat_dta.explain.pair import contact_check, explain_pair
from xai_gat_dta.models import build_dta_model, representation_schema
from xai_gat_dta.training import fit, regression_metrics, seed_everything
from xai_gat_dta.training.freeze import frozen_model
from xai_gat_dta.training.protocols import tcbb_indices, verified_tcbb

torch.set_num_threads(2)


def rows():
    return [
        DTARecord(i, str(i), str(i), s, "ACDEFGHIK"[: i + 3], float(i + 2))
        for i, s in enumerate(("ClCCO", "OCC", "CCN", "C=O"))
    ]


@pytest.mark.parametrize("name", ["graphdta-gat", "attentiondta", "gatv2"])
def test_scratch_explanations_and_training(name, tmp_path):
    seed_everything(42)

    def loader(records):
        return DataLoader(
            DTADataset(records, representation_schema(name)), batch_size=2, collate_fn=collate_dta
        )

    model = build_dta_model(name)
    initial = model.embedding_xt.weight.detach().clone()
    fit(model, loader(rows()[:2]), loader(rows()[2:]), tmp_path, epochs=1, device="cpu")
    assert not torch.equal(initial, model.embedding_xt.weight)
    info = explain_pair(model, name, rows()[0], tmp_path, steps=12, permutations=2, window=2)
    assert abs(info["shap_delta"]) < 1e-4
    assert all((tmp_path / f).is_file() for f in ("shap.png", "molecule_ig.png", "protein_ig.png"))
    assert all(info[k] >= 0 for k in ("top_change", "bottom_change", "repeat_mean_abs_difference"))


def test_padding_invariance_and_vocabulary():
    assert len(set(ATT_SMILES)) == len(ATT_SMILES) == 64
    data = DTADataset(rows(), "gatv2")
    model = build_dta_model("gatv2").eval()

    def first(samples):
        b = collate_dta(samples)
        return model(b["graph"], b["protein"], b["protein_mask"])[0]

    torch.testing.assert_close(first([data[0]]), first([data[0], data[2]]))
    assert (
        DTADataset([DTARecord(0, "a", "p", "CO", "A" * 4128, 1.0)], "gatv2")[0]["protein"].numel()
        == 4128
    )


def test_equivalent_pair_report_has_no_test_labels():
    folds = [
        [DTARecord(i, str(i), str(i), "C", "A" * 1200 + ("C" if i % 2 else "D"), float(i))]
        for i in range(6)
    ]
    a = collision_report(folds)
    assert a["graphdta"]["additional_truncation_collisions"] == 1
    assert a["gatv2"]["conflicting_development_keys"] == 2
    folds[-1][0] = DTARecord(5, "5", "5", "C", "A" * 1200 + "C", 99999.0)
    assert a == collision_report(folds)


def test_tcbb():
    order = list(range(31))
    folds = list(tcbb_indices(order))
    assert sorted(i for _, _, test in folds for i in test) == order
    assert all(not (set(a) & set(b) or set(a) & set(c) or set(b) & set(c)) for a, b, c in folds)
    assert folds == list(tcbb_indices(order))
    with pytest.raises(PermissionError):
        verified_tcbb(order, {}, len(order))
    with pytest.raises(ValueError):
        list(tcbb_indices(order, inner=[[0]] * 5))


def test_freeze_and_metrics(tmp_path):
    (tmp_path / "refit_protocol.json").write_text(json.dumps({}))
    with pytest.raises(ValueError):
        frozen_model(tmp_path / "best.pt", "davis", "gatv2")
    assert regression_metrics([1, 2, 3], [1, 2, 3])["r2"] == 1
    assert regression_metrics([1, 1, 2], [2, 2, 2])["ci"] == 0.5


def test_contacts():
    r = rows()[0]
    evidence = {
        "drug_id": "0",
        "target_id": "0",
        "sequence_sha256": hashlib.sha256(b"ACD").hexdigest(),
        "smiles": r.smiles,
        "pdb": "TEST",
        "chain": "A",
        "ligand": "fixture",
        "uniprot": "fixture",
        "mapping_evidence": "synthetic",
        "contacts": [{"position": 2, "residue": "C"}],
    }
    assert contact_check(r, [0, 1, 0], evidence, k=1)["hits"] == 1
    with pytest.raises(ValueError):
        contact_check(rows()[1], [0, 1, 0], evidence)


def test_training_reads_only_development(tmp_path, monkeypatch):
    from test_data import synthetic

    from xai_gat_dta.data.preprocess import export
    from xai_gat_dta.data.splits import compare

    b = synthetic()
    export(tmp_path, b, "davis")
    folder = tmp_path / "data/processed/v1/davis"
    monkeypatch.delenv("XAI_DATA_PARENT", raising=False)
    monkeypatch.setattr(benchmark, "require_benchmark_authorization", lambda *a: None)

    def write(path, d):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(d))

    write(
        tmp_path / "configs/benchmarks.json",
        {"datasets": {"davis": {"expected_shape": [3, 3], "expected_observed": 6}}, "sources": {}},
    )
    write(tmp_path / "reports/data/davis_audit.json", compare(b, b))
    write(
        tmp_path / "reports/data/davis_processed_verification.json",
        {"processed_sha256": benchmark.manifest(folder), "source_revisions": {}},
    )
    (folder / "test.csv").unlink()
    (folder / "affinity_raw.npy").unlink()
    train, val, _ = benchmark.load_development_fold(tmp_path, "davis", 0)
    assert len(train) == 4 and len(val) == 1
    (folder / "development.csv").write_text("tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        benchmark.load_development_fold(tmp_path, "davis", 1)


@pytest.mark.parametrize("env", ["COLAB_GPU", "GITHUB_ACTIONS", "XAI_HOSTED"])
def test_hosted_access_refused(monkeypatch, tmp_path, env):
    monkeypatch.setenv(env, "1")
    with pytest.raises(PermissionError, match="local runtime"):
        benchmark.require_benchmark_authorization(tmp_path, "davis")


def test_brics_groups_preserve_mapping_and_coverage():
    from rdkit import Chem

    from xai_gat_dta.explain.pair import fragment_groups

    mol = Chem.MolFromSmiles("CCOC(=O)NCC")
    n = mol.GetNumAtoms()
    groups, labels = fragment_groups(
        mol,
        [torch.tensor([i]) for i in range(n + 1)],
        [f"atom:{i}" for i in reversed(range(n))] + ["bond:0"],
    )
    assert 1 < len(groups) < n + 1 and labels[-1] == "bond:0"
    assert sorted(torch.cat(groups).tolist()) == list(range(n + 1))
    for group, label in zip(groups[:-1], labels[:-1]):
        assert [n - 1 - i for i in group.tolist()] == list(map(int, label.split(":")[1].split(",")))


def test_no_partial_setting1_evaluation(tmp_path, monkeypatch):
    from scripts import setting1

    def forbidden(*args, **kwargs):
        pytest.fail("Attempted evaluation before checking all refits")

    monkeypatch.setattr(setting1.subprocess, "run", forbidden)
    monkeypatch.setattr(setting1, "frozen_model", lambda *a: None)
    folder = tmp_path / "kiba" / "42" / "graphdta-gat"
    (folder / "refit").mkdir(parents=True)
    (folder / "settings.json").write_text(json.dumps({"seed": 42}))
    (folder / "refit/refit_protocol.json").write_text(
        json.dumps({"seed": 42, "settings": {"seed": 42}})
    )
    with pytest.raises(FileNotFoundError):
        setting1.run("kiba", "test", tmp_path, settings={})
