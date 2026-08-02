#!/usr/bin/env bash
# Full self-test (plan §13/§21). Run from the repo root.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p diagnostics

step() { printf '\n\033[1;36m==> %s\033[0m\n' "$1"; }
ok()   { printf '\033[1;32m    OK: %s\033[0m\n' "$1"; }
die()  { printf '\033[1;31m    FAIL: %s\033[0m\n' "$1" >&2; exit 1; }

step "1/9 host nvidia-smi"
nvidia-smi | tee diagnostics/selftest-host-nvidia-smi.txt >/dev/null
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | grep -qi "RTX 5070 Ti" \
  || die "host GPU is not RTX 5070 Ti"
ok "host sees RTX 5070 Ti"

step "2/9 CUDA inside a rootless container"
podman run --rm \
  --device nvidia.com/gpu=all \
  --security-opt=label=disable \
  docker.io/nvidia/cuda:13.0.0-base-ubuntu24.04 \
  nvidia-smi >/dev/null 2>&1 || die "rootless Podman cannot access the GPU (CDI)"
ok "rootless CUDA container works"

step "3/9 build all images"
podman compose build

step "4/9 start personaplex + protocol-adapter"
podman compose up -d personaplex protocol-adapter
echo "waiting for health..."
for i in $(seq 1 120); do
  if curl -fsS http://127.0.0.1:8766/healthz >/dev/null 2>&1 && \
     curl -fsS http://127.0.0.1:9000/healthz >/dev/null 2>&1; then
    ok "personaplex + adapter healthy"
    break
  fi
  sleep 5
  if [ "$i" = 120 ]; then
    die "timed out waiting for personaplex/adapter health. Logs:"
    podman compose logs --tail=80 personaplex protocol-adapter
  fi
done

step "5/9 synthetic PersonaPlex conversation"
podman compose exec -T protocol-adapter python tests/test_protocol_adapter.py \
  || die "synthetic protocol test failed (see diagnostics/protocol-test-metrics.json)"
ok "synthetic conversation passed (diagnostics/personaplex-output.wav)"

step "6/9 Discord codec roundtrip self-test"
podman compose exec -T discord-bot node dist/selftest.js \
  || die "discord codec roundtrip failed (see diagnostics/discord-roundtrip-metrics.json)"
ok "discord roundtrip passed (diagnostics/discord-roundtrip-output.wav)"

step "7/9 start discord bot without credentials"
set +e
podman compose up discord-bot
BOT_RC=$?
set -e
echo "bot container exit code: $BOT_RC"
podman compose logs --tail=100 discord-bot | tee diagnostics/selftest-bot-log.txt >/dev/null

grep -q "Discord integration is ready. Set DISCORD_TOKEN, DISCORD_CLIENT_ID, and DISCORD_GUILD_ID in .env." \
  diagnostics/selftest-bot-log.txt || die "bot did not print the expected readiness message"
grep -q "fatal" diagnostics/selftest-bot-log.txt \
  && die "bot log contains a fatal error" || true
ok "bot reached only the expected no-credentials state"

step "8/9 final health snapshot"
curl -fsS http://127.0.0.1:9000/healthz | tee diagnostics/selftest-personaplex-health.json
echo
curl -fsS http://127.0.0.1:8766/healthz | tee diagnostics/selftest-adapter-health.json
echo
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee diagnostics/selftest-vram.txt

step "9/9 artifacts"
echo "Listen to:"
echo "  diagnostics/personaplex-output.wav"
echo "  diagnostics/discord-roundtrip-output.wav"

printf '\n\033[1;32mALL NON-DISCORD TESTS PASSED\033[0m\n'
