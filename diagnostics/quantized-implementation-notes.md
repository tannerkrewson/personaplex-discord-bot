# Quantized implementation inspection (plan §4)

Repo: `vendor/ComfyUI_PersonaPlexMF` @ `3607fa0e1b9e94a924b58962bd6a39f6c3e6a0c6`
Inspection output: `diagnostics/quantized-implementation-inspection.txt`

## Findings

1. **Standalone WebSocket conversation server: YES.** `personaplex_src/` is a
   vendored copy of NVIDIA's `moshi` package. `moshi/moshi/server.py` runs
   `python -m moshi.server` (port 8998, `/api/chat`). The ComfyUI node wraps
   it in a subprocess with `sys.argv` set before import (the module calls
   `main()` at import time).

2. **Compatibility with NVIDIA `/api/chat`: YES.** It *is* the NVIDIA server,
   with small additive patches (query-param temperature/topk parsing, timing
   diagnostics, an extra `0x04` JSON metadata frame, voice option list,
   self-signed cert fallback).

3. **8-bit stays quantized on the GPU?** `quantize.py` provides a PyTorch
   native `QuantizedLinear` that stores weights as **int8 + FP16 per-channel
   scales** (true 8-bit *storage*, dequantized on-the-fly to FP16 for the
   matmul). BUT: `quantize_model_after_load` is **not wired into any call
   site** in this snapshot — the README overclaims. We reimplemented the
   technique in `containers/personaplex/runtime/quantized_linear.py` with
   stricter skip rules and apply it ourselves in `launch.py`.

4. **Only transformer linear layers quantized?** The community default skip
   list skips `embed/emb/lm_head/out_proj/output/norm/gating/linear_in/
   linear_out` but would still touch Mimi/depformer linears. Our
   implementation restricts quantization to `lm.transformer` (attention
   in_proj/out_proj, FFN linear1/linear2) and keeps Mimi, depformer, audio
   heads (`linears`), text head, embeddings and norms at BF16.

5. **Standard voices + text prompt:** YES — voices are `.pt` embedding files
   (NATF0..NATM3, VARF0..VARM4) from `voices.tgz` on the HF repo; text prompt
   via query param, wrapped in `<system> ... <system>` tags.

6. **Exact CLI entry point:** `python -m moshi.server --host --port
   --moshi-weight --mimi-weight --tokenizer --voice-prompt-dir --device
   [--cpu-offload] [--static] [--ssl]`. Module runs `main()` at import; we
   exec the source with the module-level `main()` stripped so `launch.py` can
   substitute the quantized loader.

## Native protocol (verified against LiveKit plugin 1.6.7)

```
GET /api/chat?voice_prompt=NATF2.pt&text_prompt=<prompt>&seed=<n>
server sends 0x00 handshake after system-prompt warmup
client -> server: 0x01 + Opus @ 24 kHz mono (sphn OpusStreamWriter)
server -> client: 0x01 + Opus @ 24 kHz mono (80 ms frames)
server -> client: 0x02 + utf-8 text token
(community adds 0x04 + JSON metadata)
```

Audio on the wire is Opus at 24 kHz; the model steps on 80 ms (1920-sample)
frames (Mimi frame rate 12.5 Hz). The internal protocol adapter converts raw
24 kHz mono s16le PCM to/from this.

## Loading path decisions (launch.py)

* Mimi + other_mimi: load CPU -> cast BF16 -> GPU (MimiRelay allows CPU Mimi
  for the `8bit-cpu-mimi` fallback mode).
* Moshi LM: `loaders.get_moshi_lm(path, device="cpu", dtype=bf16)` (never
  loads full BF16 onto the GPU first), quantize `lm.transformer` linears to
  int8 storage on CPU, then `.to("cuda")`.
* Exit nonzero if 0 layers quantized (no silent BF16 fallback).
