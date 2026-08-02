#!/usr/bin/env python3
"""
PersonaPlex 8-bit launcher for the GPU container.

Loads nvidia/personaplex-7b-v1 with true 8-bit GPU-resident weight storage
for the transformer backbone (int8 weights + FP16 per-channel scales), keeps
Mimi codec / depformer / audio heads at BF16, and serves:

  * the standard NVIDIA PersonaPlex WebSocket protocol on :8998 (/api/chat)
  * a JSON health endpoint on :9000 (/healthz)

The server protocol implementation is the upstream NVIDIA `moshi.server`
module (MIT), loaded without its module-level `main()` so we can substitute
our own quantized model loading.

Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES (MIT), Copyright (c) Kyutai
(MIT). This file: MIT.
"""

import argparse
import asyncio
import gc
import json
import os
import sys
import tarfile
import time
from pathlib import Path

import torch

# MUST be set before importing moshi modules: torch_compile_lazy checks the
# env at DECORATION time, and the quantized dequant path is incompatible with
# torch.compile/Inductor (also avoids Triton's libcuda probing entirely).
os.environ.setdefault("NO_TORCH_COMPILE", "1")
os.environ.setdefault("NO_CUDA_GRAPH", "1")

REPO_DIR = Path("/app/personaplex/moshi")
RUNTIME_DIR = Path("/app/container/runtime")

sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(RUNTIME_DIR))

from moshi.models import loaders  # noqa: E402
from moshi.models.lm import LMModel  # noqa: E402

from quantized_linear import (  # noqa: E402
    quantize_linear_layers,
    quantize_attention_in_proj,
    convert_gating_and_out_proj_to_bnb,
    QuantizedLinear,
)


# --------------------------------------------------------------------------
# Environment / CLI
# --------------------------------------------------------------------------

def env_bool(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    return v.lower() in {"1", "true", "yes", "on"}


def parse_args():
    p = argparse.ArgumentParser(description="PersonaPlex 8-bit launcher")
    p.add_argument("--host", default=os.environ.get("PERSONAPLEX_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=int(os.environ.get("PERSONAPLEX_PORT", "8998")))
    p.add_argument("--health-port", type=int, default=int(os.environ.get("PERSONAPLEX_HEALTH_PORT", "9000")))
    p.add_argument("--hf-repo", default=os.environ.get("PERSONAPLEX_MODEL", "nvidia/personaplex-7b-v1"))
    p.add_argument("--mode", default=os.environ.get("PERSONAPLEX_MODE", "8bit"),
                   choices=["8bit", "4bit", "fp8", "8bit-cpu-mimi", "minimal-offload", "none"])
    p.add_argument("--seed", type=int, default=int(os.environ.get("PERSONAPLEX_SEED", "42424242")))
    p.add_argument("--cache-dir", default=os.environ.get("HF_HOME", "/cache/huggingface"))
    return p.parse_args()


# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------

class MimiRelay:
    """Thin wrapper that routes tensors to the Mimi device/dtype and back.

    Lets Mimi live on CPU (8bit-cpu-mimi mode) or in a reduced dtype while
    the LM runs on CUDA/BF16, without changing upstream server code.
    """

    def __init__(self, mimi, out_device: torch.device):
        self._mimi = mimi
        self._out_device = out_device

    @property
    def _dtype(self):
        return next(self._mimi.parameters()).dtype

    def encode(self, x):
        codes = self._mimi.encode(x.to(self.device).to(self._dtype))
        return codes.to(self._out_device)

    def decode(self, tokens):
        pcm = self._mimi.decode(tokens.to(self.device))
        return pcm.to(self._out_device).float()

    def __getattr__(self, name):
        return getattr(self._mimi, name)

    @property
    def device(self):
        return next(self._mimi.parameters()).device


class StubMimi:
    """Vestigial second Mimi codec.

    Upstream (server.py, offline.py) loads a second Mimi and calls
    encode/decode on it, but ALWAYS discards the results (``_ = ...``). It is
    pure VRAM + compute overhead; this stub keeps the API surface (incl.
    sample_rate / frame_rate) without allocating anything.
    """

    sample_rate = 24000
    frame_rate = 12.5

    def encode(self, x):
        return None

    def decode(self, tokens):
        return None

    def streaming_forever(self, *args, **kwargs):
        pass

    def reset_streaming(self):
        pass

    @property
    def sample_rate(self):
        return self._mimi.sample_rate

    @property
    def frame_rate(self):
        return self._mimi.frame_rate


def download_hf(repo: str, cache_dir: str) -> dict:
    from huggingface_hub import hf_hub_download

    paths = {
        "moshi": hf_hub_download(repo, loaders.MOSHI_NAME, cache_dir=cache_dir),
        "mimi": hf_hub_download(repo, loaders.MIMI_NAME, cache_dir=cache_dir),
        "tokenizer": hf_hub_download(repo, loaders.TEXT_TOKENIZER_NAME, cache_dir=cache_dir),
    }
    # Voice prompts (voices.tgz) — same logic as upstream _get_voice_prompt_dir.
    voices_tgz = Path(hf_hub_download(repo, "voices.tgz", cache_dir=cache_dir))
    voices_dir = voices_tgz.parent / "voices"
    if not voices_dir.exists():
        with tarfile.open(voices_tgz, "r:gz") as tar:
            tar.extractall(path=voices_tgz.parent)
    assert voices_dir.exists(), f"voices.tgz did not contain a voices/ dir ({voices_dir})"
    paths["voices_dir"] = str(voices_dir)
    return paths


def load_mimi(mimi_path: str, device: str, dtype) -> MimiRelay:
    mimi = loaders.get_mimi(mimi_path, "cpu")
    if dtype is not None:
        mimi = mimi.to(dtype=dtype)
    out = torch.device(device)
    if device.startswith("cuda"):
        mimi = mimi.to(device=out)
    first_param = next(mimi.parameters())
    n_params = sum(p.numel() for p in mimi.parameters())
    print(f"[launch] mimi on {first_param.device} dtype={first_param.dtype} "
          f"params={n_params / 1e6:.1f}M", flush=True)
    return MimiRelay(mimi, out)


def load_lm_8bit(moshi_path: str, mode: str, device: str) -> tuple:
    """Load the LM on CPU, quantize transformer linears to int8 storage, move to GPU."""
    lm = loaders.get_moshi_lm(moshi_path, device="cpu", dtype=torch.bfloat16)
    lm.eval()
    print(f"[launch] LM loaded on CPU: params={sum(p.numel() for p in lm.parameters()) / 1e9:.2f}B", flush=True)

    quant_type = "8bit"
    if mode == "4bit":
        quant_type = "4bit"
    elif mode in ("8bit", "8bit-cpu-mimi"):
        quant_type = "8bit"

    if not env_bool("PERSONAPLEX_QUANT_DEPFORMER", True):
        # Quality-first: keep the depformer at BF16 (slower, ~40 ms/step).
        from quantized_linear import DEFAULT_SKIP_PATTERNS
        stats = quantize_linear_layers(lm, min_size=1024 * 1024,
                                       skip_patterns=DEFAULT_SKIP_PATTERNS + ["depformer"])
    else:
        stats = quantize_linear_layers(lm, min_size=1024 * 1024)
    if stats["replaced"] == 0:
        raise RuntimeError(
            f"[launch] FATAL: mode={mode} quantized 0 layers. Refusing to run in "
            f"unquantized BF16 (would OOM). Check module names."
        )
    n_inproj = quantize_attention_in_proj(lm)
    bnb_stats = convert_gating_and_out_proj_to_bnb(lm)
    reduce_kv_context(lm, ctx=int(os.environ.get("PERSONAPLEX_KV_CONTEXT", "1536")))
    print(f"[launch] quantized {stats['replaced']} transformer Linear layers + "
          f"{n_inproj} attention in_proj projections to int8 storage ({quant_type}); "
          f"skipped {stats['skipped']}", flush=True)

    lm = lm.to(device=device)
    print(f"[launch] LM moved to {device}", flush=True)
    return lm, {**stats, "in_proj_patched": n_inproj}


def load_lm_offload(moshi_path: str, device: str) -> LMModel:
    lm = loaders.get_moshi_lm(moshi_path, device=device, cpu_offload=True)
    lm.eval()
    return lm


def audit_memory(lm, mimi, other_mimi, device: str) -> dict:
    """Log module types and total memory by precision."""
    by_dtype: dict[str, tuple[int, int]] = {}
    quantized_layers = 0

    def add(tag, tensors_iter, scale):
        for name, t in tensors_iter:
            key = str(t.dtype)
            n, b = by_dtype.get(key, (0, 0))
            n += t.numel()
            b += t.numel() * scale
            by_dtype[key] = (n, b)

    for name, p in lm.named_parameters():
        add("lm", [(name, p)], p.element_size())
    for name, b in lm.named_buffers():
        add("lm", [(name, b)], b.element_size())
    for name, p in mimi._mimi.named_parameters():
        add("mimi", [(name, p)], p.element_size())
    for name, p in mimi._mimi.named_buffers():
        add("mimi", [(name, b)], b.element_size())

    # Count QuantizedLinear modules.
    for name, mod in lm.named_modules():
        if isinstance(mod, QuantizedLinear):
            quantized_layers += 1

    total_bytes = sum(b for _, b in by_dtype.values())
    print("[launch] memory audit by precision:", flush=True)
    for dtype, (n, b) in sorted(by_dtype.items()):
        print(f"[launch]   {dtype:>12}: {n / 1e6:9.1f}M elements  {b / 2**30:6.2f} GiB", flush=True)
    print(f"[launch]   quantized layers: {quantized_layers}", flush=True)
    return {
        "by_precision": {k: {"elements": v[0], "bytes": v[1]} for k, v in by_dtype.items()},
        "total_bytes": total_bytes,
        "quantized_layers": quantized_layers,
    }


def reduce_kv_context(lm: "LMModel", ctx: int = 1536) -> int:
    """Shrink the RingKVCache capacity (3000 -> ctx tokens) to save VRAM.
    A 1536-token context holds ~7.7 s of audio+text history, enough for
    conversational turn-taking, and frees ~0.8 GiB."""
    from moshi.modules.transformer import StreamingMultiheadAttention
    n = 0
    for name, attn in lm.named_modules():
        if isinstance(attn, StreamingMultiheadAttention) and attn.context is not None:
            attn.context = ctx
            n += 1
    print(f"[launch] reduced KV context to {ctx} tokens on {n} attention modules", flush=True)
    return n


def build_server_module():
    """Import moshi.server WITHOUT triggering its module-level main().

    Prefers the community fork's server.py (vendored at /app/quantized-upstream)
    which fixes the ``request["seed"]`` bug, adds per-15s timing diagnostics,
    and yields to the event loop between frames; falls back to upstream with
    the seed fix applied.
    """
    community = Path("/app/quantized-upstream/personaplex_src/moshi/moshi/server.py")
    src_path = community if community.exists() else (REPO_DIR / "moshi/server.py")
    src = src_path.read_text()
    # Upstream bug (present in both copies unless the fork fixed it):
    # `int(request["seed"])` raises KeyError whenever a seed is passed
    # (aiohttp Request.__getitem__ reads _state, not query params).
    buggy_seed = 'seed = int(request["seed"]) if "seed" in request.query else None'
    fixed_seed = (
        'seed_value = request.query.get("seed")\n'
        '        seed = None\n'
        '        if seed_value is not None:\n'
        '            try:\n'
        '                seed = int(seed_value)\n'
        '            except ValueError:\n'
        '                clog.log("warning", f"Invalid seed value: {seed_value}")'
    )
    if buggy_seed in src:
        src = src.replace(buggy_seed, fixed_seed)
        print(f"[launch] patched server.py seed handling ({src_path.name})", flush=True)
    marker = "with torch.no_grad():\n    main()"
    if marker in src:
        src = src.replace(marker, "")
    else:
        # Upstream may change; strip any module-level main() call defensively.
        lines = [ln for ln in src.splitlines() if ln.strip() != "main()"]
        src = "\n".join(lines)
    ns: dict = {"__name__": "moshi.server"}
    exec(compile(src, "server.py", "exec"), ns)
    return ns


# --------------------------------------------------------------------------
# Health server
# --------------------------------------------------------------------------

def make_health_app(state_ref, args, loaded_info: dict, mem_audit: dict, sessions_ref: dict):
    from aiohttp import web

    async def healthz(request):
        device = state_ref["device"]
        gpu_name = "unknown"
        vram_total = 0.0
        vram_alloc = 0.0
        vram_res = 0.0
        if device.type == "cuda":
            try:
                props = torch.cuda.get_device_properties(device)
                gpu_name = props.name
                vram_total = props.total_memory / 2**30
                vram_alloc = torch.cuda.memory_allocated(device) / 2**30
                vram_res = torch.cuda.memory_reserved(device) / 2**30
            except Exception as e:  # pragma: no cover
                gpu_name = f"error: {e}"
        body = {
            "status": "ok",
            "model_loaded": True,
            "mode": args.mode,
            "gpu_name": gpu_name,
            "vram_total_gib": round(vram_total, 2),
            "vram_allocated_gib": round(vram_alloc, 2),
            "vram_reserved_gib": round(vram_res, 2),
            "model_repo": args.hf_repo,
            "active_ws_sessions": sessions_ref["count"],
            "seed": args.seed,
            "memory_audit": {
                "total_model_bytes": mem_audit.get("total_bytes", 0),
                "by_precision": mem_audit.get("by_precision", {}),
                "quantized_layers": mem_audit.get("quantized_layers", 0),
            },
            "uptime_s": round(time.time() - loaded_info["started_at"], 1),
        }
        return web.json_response(body)

    app = web.Application()
    app.router.add_get("/healthz", healthz)
    app.router.add_get("/", healthz)
    return app


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

async def main_async():
    args = parse_args()
    started = time.time()

    if args.mode == "fp8":
        print("[launch] FATAL: no official FP8 checkpoint/branch is released for "
              "personaplex-7b-v1; FP8 mode is unavailable. Skipping.", flush=True)
        sys.exit(2)

    print(f"[launch] torch={torch.__version__} cuda={torch.cuda.is_available()} "
          f"mode={args.mode} repo={args.hf_repo}", flush=True)
    if not torch.cuda.is_available():
        print("[launch] FATAL: CUDA unavailable inside PersonaPlex container", flush=True)
        sys.exit(1)
    device = torch.device("cuda")
    print(f"[launch] GPU: {torch.cuda.get_device_name(0)} "
          f"capability={torch.cuda.get_device_capability(0)} "
          f"vram={torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB", flush=True)

    # Warm up cuBLAS BEFORE any cuDNN (Mimi) usage. On Blackwell/cu130 the
    # first-ever cublasCreate fails with ALLOC_FAILED if cuDNN initialized
    # first; initializing cuBLAS early avoids the failure entirely.
    _w = torch.ones(8, 8, device=device)
    _w = _w @ _w
    torch.cuda.synchronize()
    print("[launch] cuBLAS warmed up before cuDNN usage", flush=True)

    if env_bool("PERSONAPLEX_CUDA_GRAPH", False):
        # Escape hatch: force CUDA graphs back on (likely OOMs with dequant).
        os.environ.pop("NO_CUDA_GRAPH", None)
        print("[launch] CUDA graphs ENABLED via PERSONAPLEX_CUDA_GRAPH (may OOM)", flush=True)

    paths = download_hf(args.hf_repo, args.cache_dir)
    print("[launch] model files downloaded", flush=True)

    mimi_device = "cuda"
    if args.mode == "8bit-cpu-mimi":
        mimi_device = "cpu"
        print("[launch] 8bit-cpu-mimi: Mimi codec will run on CPU", flush=True)

    mimi = load_mimi(paths["mimi"], mimi_device, torch.float16)
    other_mimi = StubMimi()
    print("[launch] other_mimi stubbed (upstream discards its output; saves VRAM)", flush=True)

    if args.mode in ("8bit", "4bit", "8bit-cpu-mimi"):
        lm, qstats = load_lm_8bit(paths["moshi"], args.mode, "cuda")
    elif args.mode == "minimal-offload":
        print("[launch] minimal-offload: accelerate CPU offload, no quantization", flush=True)
        lm = load_lm_offload(paths["moshi"], "cuda")
    else:  # none
        print("[launch] mode=none: full BF16 (expected to OOM on 16 GB)", flush=True)
        lm = loaders.get_moshi_lm(paths["moshi"], device="cuda", dtype=torch.bfloat16)
        lm.eval()

    import sentencepiece
    tokenizer = sentencepiece.SentencePieceProcessor(paths["tokenizer"])

    mem_audit = audit_memory(lm, mimi, other_mimi, device.type)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ns = build_server_module()
    ServerState = ns["ServerState"]
    state = ServerState(
        mimi=mimi,
        other_mimi=other_mimi,
        text_tokenizer=tokenizer,
        lm=lm,
        device=device,
        voice_prompt_dir=paths["voices_dir"],
        save_voice_prompt_embeddings=False,
    )

    sessions_ref = {"count": 0}
    _orig_handle = ServerState.handle_chat

    async def _wrapped_handle(self, request):
        sessions_ref["count"] += 1
        try:
            return await _orig_handle(self, request)
        finally:
            sessions_ref["count"] -= 1

    ServerState.handle_chat = _wrapped_handle

    print("[launch] warming up the model...", flush=True)
    free_mem, total_mem = torch.cuda.mem_get_info()
    print(f"[launch] free VRAM before warmup: {free_mem / 2**30:.2f} GiB / {total_mem / 2**30:.2f} GiB "
          f"(allocated {torch.cuda.memory_allocated(device) / 2**30:.2f} GiB)", flush=True)
    t0 = time.time()
    try:
        state.warmup()
    except Exception:
        print(f"[launch] warmup FAILED: allocated={torch.cuda.memory_allocated(device) / 2**30:.2f} GiB "
              f"reserved={torch.cuda.memory_reserved(device) / 2**30:.2f} GiB "
              f"max_alloc={torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB", flush=True)
        raise
    torch.cuda.synchronize()
    print(f"[launch] warmup done in {time.time() - t0:.1f}s", flush=True)
    vram_after_warmup = torch.cuda.memory_allocated(device) / 2**30
    print(f"[launch] VRAM allocated after warmup: {vram_after_warmup:.2f} GiB", flush=True)

    from aiohttp import web

    app = web.Application()
    app.router.add_get("/api/chat", state.handle_chat)

    async def handle_root(_):
        return web.Response(
            text="<h1>PersonaPlex (8-bit)</h1><p>WebSocket endpoint: <code>/api/chat</code></p>"
                 "<p>Health: <a href='/healthz'>/healthz</a> on the health port</p>",
            content_type="text/html",
        )

    app.router.add_get("/", handle_root)

    health_app = make_health_app(
        {"device": device}, args,
        {"started_at": started}, mem_audit, sessions_ref,
    )

    loaded_info = {"started_at": started}
    print(
        f"READY personaplex mode={args.mode} websocket={args.host}:{args.port} "
        f"health={args.host}:{args.health_port}",
        flush=True,
    )

    # The upstream server runs ``web.run_app`` inside a module-level
    # ``torch.no_grad()`` (main() blocks forever). We stripped that for the
    # quantized loader, so request handlers run WITHOUT no_grad and the
    # mimi.decode(...).numpy() path crashes. Restore it here.
    with torch.no_grad():
        await asyncio.gather(
            web._run_app(app, host=args.host, port=args.port, print=None),
            web._run_app(health_app, host=args.host, port=args.health_port, print=None),
        )


if __name__ == "__main__":
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        sys.exit(0)
