# persona-plex-discord-bot

A full-duplex Discord voice bot backed by NVIDIA **PersonaPlex** (7B,
8-bit quantized) running on an RTX 5070 Ti in a **rootless Podman**
container. No Docker. No cloud AI. All audio is processed locally.

```
Discord Voice Gateway
        │ Opus 48 kHz stereo
        ▼
@discordjs/voice receiver
        │
        ▼
Opus decoder → PCM 48 kHz stereo
        │
        ▼
persistent FFmpeg resampler
        │ PCM 24 kHz mono, 20 ms frames
        ▼
local protocol adapter
        │ native PersonaPlex WebSocket
        ▼
8-bit PersonaPlex on RTX 5070 Ti
        │ native streaming output
        ▼
protocol adapter
        │ PCM 24 kHz mono
        ▼
persistent FFmpeg resampler
        │ PCM 48 kHz stereo
        ▼
Opus encoder → @discordjs/voice player
        │
        ▼
Discord Voice Gateway
```

## Containers

| Container | Role |
|-----------|------|
| `personaplex` | GPU-owning container. Loads `nvidia/personaplex-7b-v1` with true 8-bit GPU-resident weight storage for the transformer backbone (Mimi/depformer/audio heads stay BF16), serves the standard PersonaPlex WebSocket protocol on `:8998` and JSON health on `:9000`. |
| `protocol-adapter` | Raw-PCM bridge: `ws://127.0.0.1:8765/session` (24 kHz mono s16le, 20 ms frames) ↔ native PersonaPlex Opus protocol. Bounded queues, silence injection, metrics. Health on `:8766`. |
| `discord-bot` | Node.js/TypeScript (`@discordjs/voice` 0.19, DAVE-capable). Slash commands, voice receive/transmit pipelines, active-speaker policy, self-tests. |

## Hardware assumptions

* NVIDIA RTX 5070 Ti (16 GB VRAM, sm_120 / Blackwell)
* 32 GB system RAM
* NVIDIA host driver + CUDA 13 UMD
* Rootless Podman 5.x
* Fedora Silverblue (or any distro) — see CDI setup below

## Fedora Silverblue CDI setup (rootless, no sudo)

The host driver (`akmod-nvidia`) provides `/dev/nvidia*` and the driver
libraries in `/usr/lib64`. Rootless Podman gets the GPU through a
**CDI** spec. Two options:

### Option A (recommended): NVIDIA Container Toolkit

```bash
sudo dnf config-manager addrepo --from-repofile=https://nvidia.github.io/libnvidia-container/stable/rpm/nvidia-container-toolkit.repo
sudo rpm-ostree install nvidia-container-toolkit   # reboots Silverblue
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
podman run --rm --device nvidia.com/gpu=all --security-opt=label=disable \
  docker.io/nvidia/cuda:13.0.0-base-ubuntu24.04 nvidia-smi
```

### Option B (no host changes, user-level spec)

This repository ships a hand-written CDI spec that works rootless without
installing the toolkit:

```bash
cp config/cdi/nvidia.yaml.example ~/.config/cdi/nvidia.yaml
cp config/cdi/containers.conf.example ~/.config/containers/containers.conf
# adjust the cdi_spec_dirs path if your $HOME differs
```

The spec mounts the driver devices, `libcuda.so.1`, `libnvidia-ml.so.1`,
and `nvidia-smi` into containers. Note: rootless crun requires `rbind`
mount options (see the example file).

Verify:

```bash
podman run --rm --device nvidia.com/gpu=all --security-opt=label=disable \
  docker.io/nvidia/cuda:13.0.0-base-ubuntu24.04 nvidia-smi
```

You should see the RTX 5070 Ti with ~16 GB VRAM.

## Model license acceptance

`nvidia/personaplex-7b-v1` is gated. Accept the NVIDIA Open Model license at
<https://huggingface.co/nvidia/personaplex-7b-v1> with a Hugging Face
account, then create a token.

## Build

```bash
cp .env.example .env      # put your HF_TOKEN in it (Discord fields stay blank for now)
./scripts/build.sh        # podman compose build
```

## Run the model + adapter (no Discord needed)

```bash
./scripts/up-model.sh     # starts personaplex + protocol-adapter, tails logs
curl -fsS http://127.0.0.1:9000/healthz | jq    # model health (VRAM, mode, sessions)
curl -fsS http://127.0.0.1:8766/healthz | jq    # adapter health
```

## Tests

```bash
./scripts/selftest.sh     # full pipeline: GPU in container -> model -> synthetic
                          # conversation -> codec roundtrip -> bot no-creds state
python tests/test_protocol_adapter.py            # synthetic PersonaPlex conversation
podman compose exec discord-bot node dist/selftest.js   # codec roundtrip
```

Artifacts (gitignored):

```text
diagnostics/personaplex-output.wav
diagnostics/discord-roundtrip-output.wav
diagnostics/discord-roundtrip-metrics.json
diagnostics/protocol-test-metrics.json
```

## Benchmarking model modes

```bash
./scripts/benchmark-model-modes.sh   # 8bit, fp8, 8bit-cpu-mimi, minimal-offload, 4bit
```

Results land in `diagnostics/benchmarks/<mode>/` plus a `summary.md`.
Pick the best mode that stays realtime and fits in VRAM, then set
`PERSONAPLEX_MODE` in `.env`.

## Discord application

1. <https://discord.com/developers/applications> → New Application.
2. Bot → Reset Token (this is `DISCORD_TOKEN`).
3. Copy the Application ID (`DISCORD_CLIENT_ID`) and your server ID
   (`DISCORD_GUILD_ID`, enable Developer Mode → right-click server → Copy
   Server ID).
4. **Permissions** (invite link or `permissions` integer): `View Channels`,
   `Send Messages`, `Use Application Commands`, `Connect`, `Speak`.
   No administrator permission.
5. Put the three values in `.env` and run `./scripts/up.sh`.

Slash commands are registered on the development guild at startup:
`/join`, `/leave`, `/status`, `/reset`, `/persona prompt:`, `/voice preset:`.

## Start / stop

```bash
./scripts/up.sh          # everything
./scripts/down.sh        # everything down
./scripts/logs.sh        # follow all logs
./scripts/gpu-status.sh  # watch nvidia-smi
```

## Troubleshooting

* `unresolvable CDI devices nvidia.com/gpu=all` → CDI spec missing/broken;
  see CDI setup. `podman --log-level=debug run ...` shows spec parse errors.
* `CUDA out of memory` at model load → run `scripts/benchmark-model-modes.sh`
  and choose a lighter mode; close GPU-heavy desktop apps.
* Model won't download → accept the license + set `HF_TOKEN`.
* No model audio in tests → check `diagnostics/personaplex-output.wav` RMS and
  `diagnostics/protocol-test-metrics.json` (queue bounds, realtime factor).
* `node-gyp` fails building `@discordjs/opus` on the host → expected; the
  Discord container image builds it with `libopus-dev` (host builds are
  only needed for `tsc` and can use `npm install --ignore-scripts`).

## Known limitations

* One active human speaker at a time (active-speaker policy: first speaker
  holds the lock until 500 ms of silence). PersonaPlex output stays full
  duplex — the model keeps talking while you talk.
* Bots are ignored, including this bot's own audio (no feedback loop).
* First version targets the base `nvidia/personaplex-7b-v1` checkpoint;
  RL-Seamless can be tested later via `PERSONAPLEX_MODEL`.
* Desktop compositor shares the GPU; leave practical VRAM headroom.

## Security / privacy

* Rootless Podman only; no `--privileged` anywhere.
* GPU exposed only to the `personaplex` container.
* Model/health/WS ports are bound to `127.0.0.1` on the host; nothing is
  exposed to the LAN by default.
* `.env` is gitignored; tokens are never printed and never committed.
* Voice audio is processed entirely on this machine — nothing leaves the
  host except the (optional) Discord connection.
* No voice recording by default (diagnostics WAVs are written only when
  tests/recording are explicitly enabled).
* The bot is audible as a voice participant in the channel.
