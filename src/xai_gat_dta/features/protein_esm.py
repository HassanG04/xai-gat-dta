"""Frozen ESM-2 residue embeddings with deterministic overlapping-window caching."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor


@dataclass(frozen=True)
class ESMConfig:
    model_id: str = "facebook/esm2_t12_35M_UR50D"
    revision: str = "dcbfb6f68520d5f0eacf3999b7ce707f546173f5"
    local_path: str | None = "models/esm2_t12_35M"
    layer: int = 12
    pooling: str = "residue_mean"
    chunk_size: int = 1000
    overlap: int = 128
    batch_size: int = 2
    use_fp16: bool = True
    unknown_residue_policy: str = "reject"

    def __post_init__(self) -> None:
        if self.chunk_size < 1 or self.chunk_size > 1022 or self.overlap < 0 or self.overlap >= self.chunk_size:
            raise ValueError("Require 1 <= chunk_size <= 1022 and 0 <= overlap < chunk_size")
        if self.batch_size < 1 or self.layer < 1:
            raise ValueError("batch_size and layer must be positive")
        if self.pooling != "residue_mean":
            raise ValueError("Only residue_mean pooling is currently supported")


def _cache_key(sequence: str, config: ESMConfig) -> str:
    payload = {"sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(), **asdict(config)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _checkpoint_weight_manifest(model_dir: Path) -> list[dict[str, str | int]]:
    weight_files = sorted([*model_dir.glob("*.safetensors"), *model_dir.glob("pytorch_model*.bin")])
    if not weight_files:
        raise FileNotFoundError(f"No supported ESM checkpoint weight file found in {model_dir}")
    manifest = []
    for path in weight_files:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        manifest.append({"file": path.name, "size_bytes": path.stat().st_size,
                         "sha256": digest.hexdigest()})
    return manifest


def _windows(length: int, size: int, overlap: int) -> list[tuple[int, int]]:
    step = size - overlap
    return [(start, min(length, start + size)) for start in range(0, length, step)]


class ESMEmbeddingService:
    """Loads weights only when constructed; no checkpoint download occurs on import."""

    def __init__(self, cache_dir: Path, config: ESMConfig | None = None, device: str | None = None):
        try:
            from transformers import AutoModelForMaskedLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install requirements-xai.txt to use ESM-2") from exc
        config = config or ESMConfig()
        self.config = config
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if config.local_path is not None:
            model_source = Path(config.local_path)
            if not model_source.is_absolute():
                model_source = Path(__file__).resolve().parents[3] / model_source
            if not model_source.is_dir():
                raise FileNotFoundError(
                    f"Pinned ESM weights are absent at {model_source}. Run scripts/download_esm_model.py."
                )
            metadata_path = model_source / "xai_gat_dta_model_metadata.json"
            if not metadata_path.is_file():
                raise ValueError(f"Missing pinned-model metadata: {metadata_path}")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("model_id") != config.model_id or metadata.get("revision") != config.revision:
                raise ValueError("Local ESM checkpoint metadata does not match configured model/revision")
            actual_weights = _checkpoint_weight_manifest(model_source)
            if actual_weights != metadata.get("weights"):
                raise ValueError("Local ESM checkpoint weight files do not match their recorded SHA-256 manifest")
            model_source = str(model_source)
            load_kwargs: dict[str, object] = {"local_files_only": True}
        else:
            model_source = config.model_id
            load_kwargs = {"revision": config.revision, "local_files_only": True}
        self.tokenizer = AutoTokenizer.from_pretrained(model_source, **load_kwargs)
        loaded = AutoModelForMaskedLM.from_pretrained(
            model_source, output_loading_info=True, **load_kwargs
        )
        if isinstance(loaded, tuple):
            self.model, self.loading_info = loaded
        else:
            self.model, self.loading_info = loaded, {}
        allowed_missing = {"esm.contact_head.regression.bias", "esm.contact_head.regression.weight"}
        missing_keys = set(self.loading_info.get("missing_keys", []))
        unexpected_keys = set(self.loading_info.get("unexpected_keys", []))
        if missing_keys - allowed_missing or unexpected_keys:
            raise ValueError(
                f"Checkpoint parameter mismatch: missing={sorted(missing_keys - allowed_missing)}, "
                f"unexpected={sorted(unexpected_keys)}"
            )
        self.uninitialized_unused_parameters = sorted(missing_keys)
        self.encoder = getattr(self.model, "encoder", None)
        if self.encoder is None:
            self.encoder = self.model.esm.encoder
        if not 0 < config.layer < len(self.encoder.layer) + 1:
            raise ValueError("Requested hidden layer is not available")
        if self.model.config.hidden_size != 480 or len(self.encoder.layer) != 12:
            raise ValueError("Checkpoint does not match the expected ESM-2 t12 35M architecture (12 x 480)")
        self.model.eval().to(self.device)
        self.embedding_dim = int(self.model.config.hidden_size)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        if self.device.type == "cuda" and config.use_fp16:
            self.model.half()

    @torch.inference_mode()
    def embed(self, sequence: str) -> Tensor:
        sequence = sequence.upper()
        if not sequence or any(ch.isspace() for ch in sequence):
            raise ValueError("Protein sequence must be non-empty and contain no whitespace")
        allowed = set("ACDEFGHIKLMNPQRSTVWYXBZUO")
        invalid = set(sequence) - allowed
        if invalid:
            if self.config.unknown_residue_policy == "reject":
                raise ValueError(f"Unsupported amino-acid symbols: {sorted(invalid)}")
            raise ValueError("Unknown-residue replacement is not an approved preprocessing policy")
        key = _cache_key(sequence, self.config)
        target = self.cache_dir / f"{key}.pt"
        if target.exists():
            payload = torch.load(target, map_location="cpu", weights_only=True)
            if payload.get("key") == key:
                return payload["embedding"].float()
        windows = _windows(len(sequence), self.config.chunk_size, self.config.overlap)
        total: Tensor | None = None
        counts = torch.zeros(len(sequence), dtype=torch.float32)
        for batch_start in range(0, len(windows), self.config.batch_size):
            batch_windows = windows[batch_start:batch_start + self.config.batch_size]
            strings = [" ".join(sequence[s:e]) for s, e in batch_windows]
            tokens = self.tokenizer(strings, return_tensors="pt", padding=True, add_special_tokens=True)
            for i, (start, end) in enumerate(batch_windows):
                expected_tokens = end - start + 2
                if int(tokens["attention_mask"][i].sum()) != expected_tokens:
                    raise ValueError("ESM tokenizer did not emit exactly BOS + residues + EOS tokens")
            tokens = {k: v.to(self.device) for k, v in tokens.items()}
            output = self.model(**tokens, output_hidden_states=True)
            # ESM tokenizer yields BOS + one token per residue + EOS; attention mask excludes padding.
            hidden = output.hidden_states[self.config.layer].float()
            residue_hidden = hidden[:, 1:, :]
            for i, (start, end) in enumerate(batch_windows):
                length = end - start
                block = residue_hidden[i, :length].detach().cpu()
                if block.shape[1] != self.embedding_dim:
                    raise RuntimeError("ESM hidden dimension differs from the model configuration")
                if total is None:
                    total = torch.zeros((len(sequence), block.shape[-1]), dtype=torch.float32)
                total[start:end] += block
                counts[start:end] += 1
        if total is None or torch.any(counts == 0):
            raise RuntimeError("ESM chunk aggregation failed to cover every residue")
        embedding = total / counts[:, None]
        temp = target.with_suffix(".tmp")
        torch.save({"key": key, "embedding": embedding, "metadata": asdict(self.config)}, temp)
        temp.replace(target)
        return embedding


def download_model(model_id: str, revision: str, local_dir: Path) -> None:
    """Explicit opt-in model download helper, separate from normal imports/training."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("Install requirements-xai.txt to download model weights") from exc
    snapshot_download(repo_id=model_id, revision=revision, local_dir=str(local_dir))
    local_dir.mkdir(parents=True, exist_ok=True)
    metadata = {"model_id": model_id, "revision": revision,
                "weights": _checkpoint_weight_manifest(local_dir)}
    (local_dir / "xai_gat_dta_model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
