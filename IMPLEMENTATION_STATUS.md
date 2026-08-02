# Implementation Status

_Updated: 2026-08-02 — mid-implementation, awaiting human-supplied Hugging Face token._

| Field | Value |
|---|---|
| Selected model mode | `8bit` (target; benchmarking pending) |
| Selected upstream commits | personaplex `3428dfd9`, ComfyUI_PersonaPlexMF `3607fa0e` |
| Peak VRAM | not yet measured (model not downloaded) |
| Realtime factor | not yet measured |
| First-audio latency | not yet measured |
| Five-minute stability result | not yet run |
| Synthetic PersonaPlex test | not yet run (needs model) |
| Discord codec roundtrip test | codec path validated in-container (opus 48 kHz stereo roundtrip OK, ffmpeg OK); full model roundtrip pending |
| Remaining blocker | **HF_TOKEN** — `nvidia/personaplex-7b-v1` is gated; license acceptance + token required. Discord credentials are a later, separate step. |

## Verified so far

- Rootless Podman 5.8.4 sees the RTX 5070 Ti via CDI (`--device nvidia.com/gpu=all`
  works; user-level spec in `~/.config/cdi/nvidia.yaml`, template in
  `config/cdi/`).
- All three images build: `personaplex` (torch 2.13.0+cu130, moshi, sphn 0.1.12),
  `protocol-adapter` (sphn 0.2.1), `discord-bot` (@discordjs/voice 0.19.2 with
  DAVE; @discordjs/opus 0.10 native build).
- `personaplex` container: CUDA visible (sm_120, 15.5 GiB); `launch.py` runs;
  model download correctly rejected with invalid token (gated).
- `protocol-adapter`: `/healthz` on 8766 returns 200; WS `/session` accepts
  clients and retries the native connection.
- `discord-bot` no-credentials mode: codec deps OK, adapter/missing-credential
  states handled, prints the expected readiness message and exits 0.

## Next steps (after HF_TOKEN is provided)

1. `cp .env.example .env` and put only `HF_TOKEN` in it (Discord fields blank).
2. `./scripts/selftest.sh` — builds, starts model+adapter, synthetic
   conversation, codec roundtrip, bot no-creds state.
3. `./scripts/benchmark-model-modes.sh` — confirm 8-bit fits/stays realtime.
4. Listen to `diagnostics/personaplex-output.wav` and
   `diagnostics/discord-roundtrip-output.wav`.
5. Start the Discord bot with blank credentials and confirm it reaches only
   the expected "Discord token missing" state.

The complete media and model path is expected to pass locally once the model
is downloadable; live Discord integration requires Discord credentials and a
real channel test, which will be reported as the only remaining blocker.
