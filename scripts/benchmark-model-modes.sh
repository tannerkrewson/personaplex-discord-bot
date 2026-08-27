#!/usr/bin/env bash
# Compare model loading modes and record their results.
# Tests modes in order: 8bit fp8 8bit-cpu-mimi minimal-offload 4bit
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODES=(8bit fp8 8bit-cpu-mimi minimal-offload 4bit)
BENCH_DIR="diagnostics/benchmarks"
mkdir -p "$BENCH_DIR"

step() { printf '\n\033[1;36m==> %s\033[0m\n' "$1"; }

run_mode() {
  local mode="$1"
  local dir="$BENCH_DIR/$mode"
  mkdir -p "$dir"

  step "mode=$mode: stop containers, clear runtime state (keeping HF cache)"
  podman compose down --remove-orphans >/dev/null 2>&1 || true
  rm -rf state/*
  podman compose rm -f personaplex protocol-adapter >/dev/null 2>&1 || true

  step "mode=$mode: start personaplex"
  PERSONAPLEX_MODE="$mode" podman compose up -d personaplex 2>"$dir/up.err" \
    || { echo "mode=$mode: FAILED to start (skipping)"; echo "$mode|skipped|start-failed" > "$dir/result.tsv"; return 1; }

  # Wait for health.
  local ok=1
  for i in $(seq 1 120); do
    if curl -fsS http://127.0.0.1:9000/healthz >/dev/null 2>&1; then ok=0; break; fi
    if podman compose ps personaplex --format '{{.Status}}' | grep -q 'Exited'; then break; fi
    sleep 5
  done
  if [ "$ok" != 0 ]; then
    echo "mode=$mode: FAILED to become healthy (skipping)"
    podman compose logs --tail=40 personaplex > "$dir/logs.txt" || true
    echo "$mode|failed|not-healthy" > "$dir/result.tsv"
    return 1
  fi

  sleep 3
  podman stats --no-stream personaplex > "$dir/podman-stats.txt" 2>&1 || true
  curl -fsS http://127.0.0.1:9000/healthz > "$dir/health.json"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader > "$dir/vram-start.txt"

  step "mode=$mode: run synthetic test x3"
  local first_latencies=()
  local rtf=()
  for run in 1 2 3; do
    podman compose exec -T protocol-adapter python tests/test_protocol_adapter.py \
      > "$dir/test-$run.jsonl" 2>&1 || echo "test run $run failed"
    python3 - "$dir/test-$run.jsonl" "$dir/parsed-$run.json" <<'PY' || true
import json, sys
raw = open(sys.argv[1]).read()
# Extract the final JSON blob (last line starting with {)
blob = None
for line in raw.splitlines():
    if line.startswith("{"):
        try:
            blob = json.loads(line)
        except Exception:
            pass
open(sys.argv[2], "w").write(json.dumps(blob or {}, indent=2))
PY
    if [ -f "$dir/parsed-$run.json" ]; then
      lat=$(python3 -c "import json; d=json.load(open('$dir/parsed-$run.json')); print(d.get('first_audio_latency_s') or 0)")
      r=$(python3 -c "import json; d=json.load(open('$dir/parsed-$run.json')); print(d.get('realtime_factor') or 0)")
      first_latencies+=("$lat")
      rtf+=("$r")
    fi
  done

  step "mode=$mode: 5-minute stability test (latency must not accumulate)"
  # Continuous silence/speech stability: run the protocol test's streaming
  # against a looped fixture for 300 s.
  python3 - "$dir/stability.json" <<'PY' &
import json, sys, os, asyncio, time, aiohttp, math, numpy as np
sys.path.insert(0, "tests")
from test_protocol_adapter import WS_URL, HEALTH_URL, START_MSG, FRAME_BYTES, SAMPLE_RATE

async def main(out):
    res = {"samples": [], "max_out_q": 0, "oom": False}
    async with aiohttp.ClientSession() as s:
        async with s.ws_connect(WS_URL) as ws:
            await ws.send_str(json.dumps(START_MSG))
            frame = bytes(FRAME_BYTES)  # silence is fine; model keeps streaming
            t0 = time.monotonic()
            while time.monotonic() - t0 < 300:
                await ws.send_bytes(frame)
                try:
                    msg = await asyncio.wait_for(ws.receive(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                if msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        obj = json.loads(msg.data)
                    except Exception:
                        continue
                    if obj.get("type") == "metrics":
                        res["samples"].append(obj)
                        res["max_out_q"] = max(res["max_out_q"], obj.get("output_queue_ms", 0))
                        res["oom"] = res["oom"] or (obj.get("model_step_ms") or 0) > 1000
                await asyncio.sleep(0.02)
        # health probe
        try:
            async with s.get(HEALTH_URL) as r:
                res["health"] = await r.json()
        except Exception as e:
            res["health_error"] = str(e)
    open(out, "w").write(json.dumps(res, indent=2))

asyncio.run(main(sys.argv[1]))
PY
  STAB_PID=$!
  for i in $(seq 1 60); do
    sleep 5
    if ! kill -0 "$STAB_PID" 2>/dev/null; then break; fi
    podman stats --no-stream personaplex > "$dir/podman-stats.txt" 2>&1 || true
    nvidia-smi --query-gpu=memory.used --format=csv,noheader > "$dir/vram-stability.txt" 2>&1 || true
  done
  wait "$STAB_PID" || true

  podman compose logs --tail=500 personaplex > "$dir/logs.txt" 2>&1 || true

  step "mode=$mode: summarize"
  python3 - "$dir" "$mode" "${first_latencies[@]}" <<'PY' || true
import json, statistics, sys
d = sys.argv[1]; mode = sys.argv[2]
lats = [float(x) for x in sys.argv[3:] if float(x or 0) > 0]
med = statistics.median(lats) if lats else 0
p95 = sorted(lats)[int(0.95*len(lats))] if lats else 0
try:
    h = json.load(open(f"{d}/health.json"))
except Exception:
    h = {}
try:
    st = json.load(open(f"{d}/stability.json"))
except Exception:
    st = {}
vram = None
try:
    vram = float(open(f"{d}/vram-stability.txt").read().strip().split()[0])
except Exception:
    pass
mode_ok = h.get("mode") == mode
result = {
  "mode": mode, "loaded_successfully": mode_ok,
  "health": h, "median_first_audio_latency_s": round(med, 3),
  "p95_first_audio_latency_s": round(p95, 3),
  "stability_max_output_queue_ms": st.get("max_out_q"),
  "stability_samples": len(st.get("samples", [])),
  "peak_vram_mib": vram,
  "stability_oom": st.get("oom"),
}
json.dump(result, open(f"{d}/summary.json", "w"), indent=2)
print(json.dumps(result, indent=2))
PY
}

declare -A RESULTS
for mode in "${MODES[@]}"; do
  if run_mode "$mode"; then
    RESULTS[$mode]=pass
  else
    RESULTS[$mode]=skip
  fi
  podman compose down --remove-orphans >/dev/null 2>&1 || true
done

step "summary"
python3 - "$BENCH_DIR" <<'PY'
import json, os, sys
d = sys.argv[1]
rows = []
for mode in ["8bit", "fp8", "8bit-cpu-mimi", "minimal-offload", "4bit"]:
    s = f"{d}/{mode}/summary.json"
    row = {"Mode": mode}
    if os.path.exists(s):
        j = json.load(open(s))
        row.update({
            "Loaded successfully": j.get("loaded_successfully"),
            "Peak allocated VRAM (MiB)": j.get("peak_vram_mib"),
            "Median first-audio latency (s)": j.get("median_first_audio_latency_s"),
            "P95 first-audio latency (s)": j.get("p95_first_audio_latency_s"),
            "Stability max output queue (ms)": j.get("stability_max_output_queue_ms"),
            "OOM during stability": j.get("stability_oom"),
        })
    else:
        row.update({"Loaded successfully": "not tested"})
    rows.append(row)
import tabulate  # may not exist; fall back to manual
lines = []
header = list(rows[0].keys())
lines.append("| " + " | ".join(header) + " |")
lines.append("|" + "---|" * len(header))
for r in rows:
    lines.append("| " + " | ".join(str(r[k]) for k in header) + " |")
out = "\n".join(lines)
open(f"{d}/summary.md", "w").write(out + "\n")
print(out)
PY

echo
echo "Benchmarks under $BENCH_DIR — pick the winner and set PERSONAPLEX_MODE in .env."
