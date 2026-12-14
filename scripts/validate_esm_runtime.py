"""Validate the locally pinned ESM-2 checkpoint with synthetic CUDA sequences only."""

import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xai_gat_dta.features.protein_esm import ESMConfig, ESMEmbeddingService, _windows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--sequence-length", type=int, default=2150)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required for this runtime validation")
if args.sequence_length <= 1000:
    raise ValueError("Use a synthetic sequence longer than one chunk")

repo = Path(__file__).resolve().parents[1]
config = ESMConfig()
model_dir = repo / config.local_path
if not model_dir.is_dir():
    raise FileNotFoundError(f"Pinned weights are missing: {model_dir}")
cache_root = repo / "artifacts"
cache_root.mkdir(parents=True, exist_ok=True)
cache_dir = Path(tempfile.mkdtemp(prefix="esm_runtime_validation_", dir=cache_root))
sequence = ("ACDEFGHIKLMNPQRSTVWY" * ((args.sequence_length + 19) // 20))[:args.sequence_length]
service = ESMEmbeddingService(cache_dir, config=config, device="cuda")
windows = _windows(len(sequence), config.chunk_size, config.overlap)
coverage = torch.zeros(len(sequence), dtype=torch.int64)
for start, end in windows:
    coverage[start:end] += 1
if int(coverage.min()) < 1:
    raise AssertionError("Chunk schedule did not cover every residue")

captured_hidden = []
call_count = 0


def capture_hidden(module, inputs, output):
    nonlocal_call_count[0] += 1
    captured_hidden.append(output.hidden_states[config.layer].detach().float().cpu())


nonlocal_call_count = [0]
hook = service.model.register_forward_hook(capture_hidden)
torch.cuda.synchronize()
baseline_allocated = torch.cuda.memory_allocated(service.device)
torch.cuda.reset_peak_memory_stats(service.device)
start_time = time.perf_counter()
embedding = service.embed(sequence)
torch.cuda.synchronize()
elapsed_seconds = time.perf_counter() - start_time
first_call_count = nonlocal_call_count[0]
peak_allocated = torch.cuda.max_memory_allocated(service.device)
peak_reserved = torch.cuda.max_memory_reserved(service.device)
cache_files = list(cache_dir.glob("*.pt"))
if len(cache_files) != 1:
    raise AssertionError(f"Expected exactly one cache file, found {len(cache_files)}")

# Independently reconstruct the configured overlap-weighted mean from actual model outputs.
expected_sum = torch.zeros_like(embedding)
expected_count = torch.zeros(len(sequence), dtype=torch.float32)
for batch_index, batch_start in enumerate(range(0, len(windows), config.batch_size)):
    window_batch = windows[batch_start:batch_start + config.batch_size]
    hidden = captured_hidden[batch_index]
    for row, (start, end) in enumerate(window_batch):
        size = end - start
        expected_sum[start:end] += hidden[row, 1:size + 1]
        expected_count[start:end] += 1
expected_embedding = expected_sum / expected_count[:, None]
aggregation_max_abs_error = float((expected_embedding - embedding).abs().max())
if not torch.allclose(expected_embedding, embedding, atol=1e-6, rtol=1e-5):
    raise AssertionError("Actual embedding differs from independently reconstructed overlap aggregation")

captured_hidden.clear()
second_embedding = service.embed(sequence)
if nonlocal_call_count[0] != first_call_count:
    raise AssertionError("Cache reuse unexpectedly performed model inference")
if not torch.equal(embedding, second_embedding):
    raise AssertionError("Cached embedding differs from first inference")
hook.remove()
if embedding.shape != (len(sequence), 480) or not torch.isfinite(embedding).all():
    raise AssertionError(f"Unexpected shape or non-finite values: {tuple(embedding.shape)}")

weight_path = model_dir / "pytorch_model.bin"
result = {
    "model_id": config.model_id,
    "revision": config.revision,
    "local_model_path": str(model_dir),
    "checkpoint_weight_file": weight_path.name,
    "checkpoint_weight_bytes": weight_path.stat().st_size,
    "checkpoint_weight_sha256": sha256_file(weight_path),
    "tokenizer_loaded": True,
    "unexpected_checkpoint_parameters": service.loading_info.get("unexpected_keys", []),
    "uninitialized_unused_parameters": service.uninitialized_unused_parameters,
    "cuda_device": torch.cuda.get_device_name(service.device),
    "cuda_runtime": torch.version.cuda,
    "gpu_total_bytes": torch.cuda.get_device_properties(service.device).total_memory,
    "gpu_allocated_before_inference_bytes": baseline_allocated,
    "gpu_peak_allocated_bytes": peak_allocated,
    "gpu_peak_reserved_bytes": peak_reserved,
    "gpu_peak_allocated_delta_bytes": max(0, peak_allocated - baseline_allocated),
    "sequence_length": len(sequence),
    "embedding_shape": list(embedding.shape),
    "embedding_dtype": str(embedding.dtype),
    "finite": bool(torch.isfinite(embedding).all()),
    "chunk_size": config.chunk_size,
    "overlap": config.overlap,
    "windows": [list(pair) for pair in windows],
    "min_residue_coverage": int(coverage.min()),
    "max_residue_coverage": int(coverage.max()),
    "model_forward_calls_first_pass": first_call_count,
    "cache_file_count": len(cache_files),
    "cache_reuse_no_inference": True,
    "overlap_aggregation_max_abs_error": aggregation_max_abs_error,
    "first_inference_seconds": elapsed_seconds,
    "fp16_model_on_cuda": next(service.model.parameters()).dtype == torch.float16,
    "cache_dir": str(cache_dir),
}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
