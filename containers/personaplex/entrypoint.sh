#!/usr/bin/env bash
set -euo pipefail

: "${HF_TOKEN:?HF_TOKEN is required after accepting the PersonaPlex model license}"

export HF_HOME="${HF_HOME:-/cache/huggingface}"
export PERSONAPLEX_MODE="${PERSONAPLEX_MODE:-8bit}"
export PERSONAPLEX_MODEL="${PERSONAPLEX_MODEL:-nvidia/personaplex-7b-v1}"
export PERSONAPLEX_PORT="${PERSONAPLEX_PORT:-8998}"
# Reduce allocator fragmentation (plan §17).
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# Eager execution only: the quantized dequant path is incompatible with
# torch.compile (must be set before any moshi import) and CUDA graphs.
export NO_TORCH_COMPILE="${NO_TORCH_COMPILE:-1}"
export NO_CUDA_GRAPH="${NO_CUDA_GRAPH:-1}"

python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable inside PersonaPlex container")
print("device:", torch.cuda.get_device_name(0))
print("capability:", torch.cuda.get_device_capability(0))
print("VRAM GiB:", torch.cuda.get_device_properties(0).total_memory / 2**30)
PY

exec python /app/container/launch.py
