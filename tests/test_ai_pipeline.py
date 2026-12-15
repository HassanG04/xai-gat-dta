from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from xai_gat_dta.data.authorization import require_benchmark_authorization
from xai_gat_dta.data.dataset import DTADataset, DTARecord, collate_dta, graphdta_sequence_tokens
from xai_gat_dta.explain.grouped import (
    grouped_permutation_shapley,
    grouped_shap_values,
    molecular_protein_groups,
)
from xai_gat_dta.explain.ig import integrated_gradients
from xai_gat_dta.features.molecular import gatv2_graph_from_smiles, graphdta_graph_from_smiles
from xai_gat_dta.models import (
    GATv2DTA,
    GraphDTAGAT,
    build_dta_model,
    representation_schema,
)
from xai_gat_dta.training.engine import fit, predict
from xai_gat_dta.training.metrics import regression_metrics
from xai_gat_dta.visualization import (
    save_group_attributions,
    save_molecule_attributions,
    save_prediction_scatter,
    save_residue_attributions,
)


def test_esm_chunk_windows_cover_sequence_with_configured_overlap():
    from xai_gat_dta.features.protein_esm import _windows
    windows = _windows(2200, 1000, 128)
    assert windows[0] == (0, 1000)
    assert windows[1] == (872, 1872)
    assert windows[2] == (1744, 2200)
    assert windows[0][1] - windows[1][0] == 128


def test_esm_embedding_masks_special_tokens_and_uses_persistent_cache(tmp_path, monkeypatch):
    import transformers

    from xai_gat_dta.features.protein_esm import ESMConfig, ESMEmbeddingService

    calls = {"forward": 0}

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

        def __call__(self, sequences, **kwargs):
            words = [s.split() for s in sequences]
            max_len = max(map(len, words)) + 2
            ids = torch.zeros((len(words), max_len), dtype=torch.long)
            mask = torch.zeros_like(ids)
            for row, tokens in enumerate(words):
                ids[row, :len(tokens) + 2] = 1
                mask[row, :len(tokens) + 2] = 1
            return {"input_ids": ids, "attention_mask": mask}

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = SimpleNamespace(layer=[object() for _ in range(12)])
            self.config = SimpleNamespace(hidden_size=480)
            self.anchor = torch.nn.Parameter(torch.zeros(()))

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

        def forward(self, input_ids, attention_mask, output_hidden_states):
            calls["forward"] += 1
            hidden = input_ids.float().unsqueeze(-1).repeat(1, 1, 480) + 3
            return SimpleNamespace(hidden_states=tuple(hidden for _ in range(13)))

    monkeypatch.setattr(transformers, "AutoTokenizer", FakeTokenizer)
    monkeypatch.setattr(transformers, "AutoModelForMaskedLM", FakeModel)
    config = ESMConfig(chunk_size=4, overlap=1, batch_size=2, use_fp16=False, local_path=None)
    service = ESMEmbeddingService(tmp_path, config=config, device="cpu")
    embedding = service.embed("ACDEFG")
    assert embedding.shape == (6, 480)
    assert torch.all(embedding >= 4)  # BOS/EOS IDs are not included in residue output.
    first_calls = calls["forward"]
    assert first_calls >= 1
    assert torch.equal(embedding, service.embed("ACDEFG"))
    assert calls["forward"] == first_calls
    with pytest.raises(ValueError, match="Unsupported"):
        service.embed("ACJ")


def _batch(schema="gatv2", device="cpu"):
    fn = gatv2_graph_from_smiles if schema == "gatv2" else graphdta_graph_from_smiles
    graph = fn("CCO", molecule_id="d")
    from torch_geometric.data import Batch
    graph = Batch.from_data_list([graph, fn("C", molecule_id="e")]).to(device)
    if schema == "gatv2":
        protein = torch.randn(2, 4, 6, device=device)
        mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool, device=device)
        return graph, protein, mask
    return graph, torch.randint(0, 26, (2, 1000), device=device)


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_model_forward_and_backward(device):
    graph, protein, mask = _batch("gatv2", device)
    model = GATv2DTA(protein_dim=6, hidden=8, heads=2).to(device)
    result = model(graph, protein, mask)
    assert result.shape == (2,) and torch.isfinite(result).all()
    result.sum().backward()
    assert model.conv1.lin_l.weight.grad is not None
    graph, tokens = _batch("graphdta", device)
    baseline = GraphDTAGAT().to(device)
    pred = baseline(graph, tokens)
    assert pred.shape == (2,) and torch.isfinite(pred).all()
    pred.sum().backward()


def test_model_factory_keeps_model_and_data_schemas_aligned():
    assert representation_schema("graphdta-gat") == "graphdta"
    assert representation_schema("gatv2") == "gatv2"
    assert isinstance(build_dta_model("graphdta-gat", {"protein_length": 32}), GraphDTAGAT)
    assert isinstance(build_dta_model("gatv2", {"protein_dim": 6, "hidden": 8}), GATv2DTA)
    with pytest.raises(ValueError, match="Unknown DTA model"):
        build_dta_model("deepdta")


def test_graphdta_respects_configured_protein_length():
    graph, _ = _batch("graphdta")
    model = GraphDTAGAT(protein_length=32)
    tokens = torch.randint(0, 26, (2, 32))
    prediction = model(graph, tokens)
    assert prediction.shape == (2,) and torch.isfinite(prediction).all()
    with pytest.raises(ValueError, match=r"\[batch, 32\]"):
        model(graph, torch.zeros((2, 1000), dtype=torch.long))


def test_dataset_pairing_and_batch_shapes():
    records = [DTARecord(0, "d1", "p1", "CC", "ACD", 7.0),
               DTARecord(1, "d2", "p2", "C", "AC", 6.0)]
    proteins = {"p1": torch.ones(3, 6), "p2": torch.ones(2, 6) * 2}
    dataset = DTADataset(records, proteins, "gatv2", protein_sequences={"p1": "ACD", "p2": "AC"})
    batch = collate_dta([dataset[0], dataset[1]])
    assert batch["graph"].num_graphs == 2
    assert batch["protein"].shape == (2, 3, 6)
    assert batch["protein_mask"].tolist() == [[True, True, True], [True, True, False]]
    assert batch["sample_index"].tolist() == [0, 1]
    assert batch["drug_id"] == ["d1", "d2"]


def test_graphdta_token_policy_and_gated_benchmark_access(monkeypatch):
    from xai_gat_dta.data import authorization

    assert graphdta_sequence_tokens("ACD").shape == (1000,)
    assert graphdta_sequence_tokens("ACDE" * 251).shape == (1000,)
    def reject_private_check(_repository):
        raise PermissionError("Private repository verification failed in isolated test")

    monkeypatch.setattr(authorization, "_verify_private_repository", reject_private_check)
    with pytest.raises(PermissionError, match="(?i)private"):
        require_benchmark_authorization(Path.cwd(), "davis")


def test_grouped_permutation_shapley_and_metrics():
    values = torch.tensor([1.0, 2.0, 3.0])
    baseline = torch.zeros_like(values)
    predict = lambda x: x.sum()
    result = grouped_permutation_shapley(predict, values, baseline,
                                         [torch.tensor([0, 1]), torch.tensor([2])], permutations=8)
    assert torch.allclose(result, torch.tensor([3.0, 3.0]))
    metrics = regression_metrics([1, 2, 3], [1, 2, 3])
    assert metrics["rmse"] == metrics["mae"] == 0 and metrics["ci"] == 1


def test_captum_ig_and_grouped_shap_smoke(tmp_path):
    torch.manual_seed(123)
    graph = gatv2_graph_from_smiles("CC")
    from torch_geometric.data import Batch
    graph = Batch.from_data_list([graph])
    protein = torch.randn(1, 3, 6)
    mask = torch.ones((1, 3), dtype=torch.bool)
    model = GATv2DTA(protein_dim=6, hidden=4, heads=1).eval()
    result = integrated_gradients(model, graph, protein, mask, steps=128)
    assert result["atom_features"].shape == graph.x.shape
    assert result["bond_features"].shape == graph.edge_attr.shape
    assert result["protein_residues"].shape == (1, 3)
    assert torch.isfinite(result["completeness_delta"]).all()
    assert result["completeness_delta"].abs().max() < 0.05
    groups, labels = molecular_protein_groups(graph, protein, residue_window=2)
    flat_size = graph.x.numel() + graph.edge_attr.numel() + protein.numel()
    assert sorted(i for group in groups for i in group.tolist()) == list(range(flat_size))
    assert len(groups) == len(labels)
    save_molecule_attributions("CC", result["atom_features"].sum(-1).detach().numpy(),
                               tmp_path / "molecule.png",
                               result["bond_features"].sum(-1).mean().detach().reshape(1).numpy())
    save_residue_attributions("ACD", result["protein_residues"].squeeze(0).detach().numpy(),
                              tmp_path / "protein.png")

    values, base = torch.tensor([1.0, 2.0]), torch.zeros(2)
    shap_values, base_value, _ = grouped_shap_values(
        lambda x: x.sum(), values, base,
        [torch.tensor([0]), torch.tensor([1])], max_evals=10
    )
    assert torch.allclose(torch.as_tensor(shap_values).float().reshape(-1),
                          torch.tensor([1.0, 2.0]), atol=1e-5)
    assert abs(float(base_value) + float(torch.as_tensor(shap_values).sum()) - 3.0) < 1e-5
    save_group_attributions(["atom0", "protein0"], shap_values, tmp_path / "shap.png")
    save_prediction_scatter([1, 2], [1.1, 1.9], tmp_path / "predictions.png")
    assert (tmp_path / "molecule.png").exists() and (tmp_path / "protein.png").exists()


def test_synthetic_smoke_training_both_models(tmp_path):
    class ValidationLoader(list):
        @property
        def dataset(self):
            return [self[0]]

    graph, protein, mask = _batch("gatv2")
    gatv2_batches = [{"graph": graph, "protein": protein, "protein_mask": mask,
                      "target": torch.tensor([1., 2.]), "sample_index": torch.tensor([0, 1]),
                      "drug_id": ["d1", "d2"], "target_id": ["p1", "p2"]}]
    model = GATv2DTA(protein_dim=6, hidden=8, heads=2)
    gatv2_output = tmp_path / "gatv2"
    history = fit(model, gatv2_batches, ValidationLoader(gatv2_batches), gatv2_output,
                  epochs=1, patience=1)
    assert len(history) == 1 and (gatv2_output / "best.pt").exists()
    assert all(torch.isfinite(torch.tensor(history[0][key])) for key in ("train_mse", "validation_mse"))
    assert (gatv2_output / "validation_metrics.json").exists()
    assert (gatv2_output / "validation_predictions.csv").exists()
    gatv2_checkpoint = torch.load(gatv2_output / "best.pt", map_location="cpu", weights_only=False)
    assert gatv2_checkpoint["model_class"] == "GATv2DTA"
    loaded_gatv2 = GATv2DTA(**gatv2_checkpoint["model_config"])
    loaded_gatv2.load_state_dict(gatv2_checkpoint["model"])
    y_true, y_pred, metadata = predict(loaded_gatv2, gatv2_batches, device="cpu")
    assert len(y_true) == len(y_pred) == len(metadata) == 2
    assert torch.isfinite(torch.tensor(y_pred)).all()

    graph, tokens = _batch("graphdta")
    baseline_batches = [{"graph": graph, "protein": tokens, "target": torch.tensor([1., 2.]),
                         "sample_index": torch.tensor([2, 3]), "drug_id": ["d3", "d4"],
                         "target_id": ["p3", "p4"]}]
    baseline = GraphDTAGAT()
    baseline_output = tmp_path / "baseline"
    history = fit(baseline, baseline_batches, ValidationLoader(baseline_batches), baseline_output,
                  epochs=1, patience=1)
    assert len(history) == 1 and (baseline_output / "best.pt").exists()
    assert all(torch.isfinite(torch.tensor(history[0][key])) for key in ("train_mse", "validation_mse"))
    assert (baseline_output / "validation_metrics.json").exists()
    assert (baseline_output / "validation_predictions.csv").exists()
    baseline_checkpoint = torch.load(baseline_output / "best.pt", map_location="cpu", weights_only=False)
    assert baseline_checkpoint["model_class"] == "GraphDTAGAT"
    loaded_baseline = GraphDTAGAT(**baseline_checkpoint["model_config"])
    loaded_baseline.load_state_dict(baseline_checkpoint["model"])
    y_true, y_pred, metadata = predict(loaded_baseline, baseline_batches, device="cpu")
    assert len(y_true) == len(y_pred) == len(metadata) == 2
    assert torch.isfinite(torch.tensor(y_pred)).all()
