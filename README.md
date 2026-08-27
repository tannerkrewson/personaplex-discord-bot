# PersonaPlex Discord Bot

This project connects a Discord voice channel to local NVIDIA PersonaPlex
inference. The current setup was made to work on Linux with an NVIDIA RTX
5070 Ti and rootless Podman. It is not a universal installer.

The setup may need changes for another GPU, Linux distribution, NVIDIA driver,
or container runtime. If you want to run it on your machine, give this
repository to a coding agent and ask it to adapt the files to your hardware
and operating system. Review its changes before you run them.

The model is gated and is not included in this repository. This project is
experimental. Expect to debug it.

## How It Works

The bot uses three containers:

| Container | Purpose |
| --- | --- |
| `personaplex` | Loads the PersonaPlex model on the GPU. |
| `protocol-adapter` | Converts raw PCM audio to and from the native PersonaPlex WebSocket protocol. |
| `discord-bot` | Connects to Discord and manages voice audio and slash commands. |

Audio stays on the host for model inference. Discord audio still passes
through Discord.

## Requirements

- Linux with Podman and a working `podman compose` provider.
- An NVIDIA GPU with enough VRAM. The reference system has 16 GB of VRAM.
- An NVIDIA driver that supports the CUDA version used by the container image.
- A Hugging Face account with access to `nvidia/personaplex-7b-v1`.
- A Discord application and bot account for live Discord use.
- `curl`, `jq`, and `nvidia-smi` on the host.

The included CDI example targets Fedora Silverblue and rootless Podman. Other
systems will need different device and driver paths.

## Setup

Clone the repository with its submodules:

```bash
git clone --recurse-submodules https://github.com/tannerkrewson/personaplex-discord-bot.git
cd personaplex-discord-bot
```

For an existing clone, run:

```bash
git submodule update --init --recursive
```

Configure NVIDIA CDI for rootless Podman. Edit the example files for your
driver and home directory before copying them:

```bash
mkdir -p "$HOME/.config/cdi" "$HOME/.config/containers"
cp config/cdi/nvidia.yaml.example "$HOME/.config/cdi/nvidia.yaml"
cp config/cdi/containers.conf.example "$HOME/.config/containers/containers.conf"
```

Test GPU access:

```bash
podman run --rm \
  --device nvidia.com/gpu=all \
  --security-opt=label=disable \
  docker.io/nvidia/cuda:13.0.0-base-ubuntu24.04 nvidia-smi
```

Accept the NVIDIA Open Model license on the
[PersonaPlex model page](https://huggingface.co/nvidia/personaplex-7b-v1),
then create a Hugging Face token.

Create the local environment file. Never commit it:

```bash
cp .env.example .env
```

Set `HF_TOKEN` in `.env`. Set `DISCORD_TOKEN`, `DISCORD_CLIENT_ID`, and
`DISCORD_GUILD_ID` only when you are ready to run the bot.

## Build And Test

Build all containers:

```bash
./scripts/build.sh
```

Start the model and protocol adapter without Discord:

```bash
./scripts/up-model.sh
curl -fsS http://127.0.0.1:9000/healthz | jq
curl -fsS http://127.0.0.1:8766/healthz | jq
```

Run the full local self-test:

```bash
./scripts/selftest.sh
```

The self-test needs the reference NVIDIA GPU. It builds the images, checks
CUDA access, runs a synthetic conversation, checks the Discord codec path,
and checks the bot's no-credentials state. Generated logs, metrics, and audio
files are written to `diagnostics/` and are ignored by Git.

To compare model modes, run:

```bash
./scripts/benchmark-model-modes.sh
```

Choose a mode that fits your GPU and stays real time. Set it with
`PERSONAPLEX_MODE` in `.env`.

## Run The Bot

Set these values in `.env`:

```text
DISCORD_TOKEN=...
DISCORD_CLIENT_ID=...
DISCORD_GUILD_ID=...
HF_TOKEN=...
```

Invite the bot with these permissions:

- View Channels
- Send Messages
- Use Application Commands
- Connect
- Speak

Start and stop the stack:

```bash
./scripts/up.sh
./scripts/logs.sh
./scripts/down.sh
```

The bot registers these guild slash commands:

- `/join` joins your voice channel.
- `/leave` leaves and closes the session.
- `/status` shows session status.
- `/reset` recreates the session.
- `/persona` changes the next session's prompt.
- `/voice` selects a PersonaPlex voice preset.

## Configuration

Common settings are in `.env.example`:

- `PERSONAPLEX_MODE` selects the model loading mode. `8bit` is the reference
  mode for a 16 GB RTX 5070 Ti.
- `PERSONAPLEX_VOICE` selects the default voice preset.
- `PERSONAPLEX_TEXT_PROMPT` sets the default persona.
- `PERSONAPLEX_SEED` sets the model seed.
- `ACTIVE_SPEAKER_RELEASE_MS` controls active-speaker handoff.
- `LOG_LEVEL` controls bot logging.

The bot handles one active human speaker at a time. It ignores bot audio to
avoid feedback. The first model response can take about ten seconds while the
model warms up.

## Security And Privacy

- Keep `.env` private. It contains Discord and Hugging Face credentials.
- The default ports bind to `127.0.0.1`.
- The GPU is assigned only to the `personaplex` container.
- The containers do not use `--privileged`.
- The model runs locally, but Discord voice data is sent to and received from
  Discord as part of normal bot operation.
- Tests can write audio files under `diagnostics/`. Recording is not part of
  normal bot operation.

## Licenses

The application code in this repository is available under the MIT License;
see [LICENSE](LICENSE). The upstream submodules retain their own license
files. The PersonaPlex model is subject to NVIDIA's model license and is not
covered by this repository's MIT License.
