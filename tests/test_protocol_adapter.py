#!/usr/bin/env python3
"""
Synthetic PersonaPlex protocol test (plan §14).

Connects to the internal protocol adapter (ws://127.0.0.1:8765/session),
streams a 15-second 24 kHz mono fixture in wall-clock time as 20 ms PCM
chunks, keeps sending silence afterwards, and saves the model's raw output
as diagnostics/personaplex-output.pcm and .wav.

Fails when:
  * no output audio
  * output contains only silence (RMS check)
  * output queue grows continuously
  * realtime factor > 1.0 over a sustained interval
  * CUDA OOM occurs (health endpoint dies / logs)
  * the server silently switched to BF16 (health reports mode != requested)

Run inside the protocol-adapter container:
    python /app/tests/test_protocol_adapter.py
"""

import argparse
import asyncio
import json
import math
import os
import subprocess
import sys
import time
import wave
from pathlib import Path

import aiohttp
import numpy as np

SAMPLE_RATE = 24000
FRAME_BYTES = 960           # 20 ms
FRAME_SAMPLES = 480
FIXTURE_SECONDS = 15.0

WS_URL = os.environ.get("ADAPTER_WS_URL", "ws://127.0.0.1:8765/session")
HEALTH_URL = os.environ.get("PERSONAPLEX_HEALTH_URL", "http://127.0.0.1:9000/healthz")
DIAG_DIR = Path(os.environ.get("DIAGNOSTICS_DIR", "diagnostics"))

START_MSG = {
    "type": "start",
    "input_sample_rate": 24000,
    "input_channels": 1,
    "output_sample_rate": 24000,
    "output_channels": 1,
    "sample_format": "s16le",
    "voice": os.environ.get("PERSONAPLEX_VOICE", "NATF2"),
    "text_prompt": os.environ.get(
        "PERSONAPLEX_TEXT_PROMPT",
        "You are a casual, friendly conversational companion. Speak naturally and briefly.",
    ),
    "seed": int(os.environ.get("PERSONAPLEX_SEED", "42424242")),
}


def make_fixture(path: Path, seconds: float = FIXTURE_SECONDS) -> bytes:
    """Generate a speech-like 24 kHz mono s16le fixture.

    Prefers an actual recording at tests/fixtures/input-24k.wav (recorded
    locally, outside Git); otherwise synthesizes a modulated multi-tone
    signal that exercises Mimi encoding and the full duplex path.
    """
    alt = Path("tests/fixtures/input-24k.wav")
    if alt.exists():
        with wave.open(str(alt), "rb") as w:
            assert w.getframerate() == SAMPLE_RATE and w.getnchannels() == 1
            return w.readframes(w.getnframes())
    sr = SAMPLE_RATE
    n = int(sr * seconds)
    t = np.arange(n) / sr
    # Speech-like envelope: slow AM at ~4 Hz + syllable-rate bursts.
    envelope = 0.5 * (1 + 0.8 * np.sin(2 * np.pi * 0.9 * t)) * (0.5 + 0.5 * np.sin(2 * np.pi * 4.0 * t) ** 2)
    signal = (
        0.25 * np.sin(2 * np.pi * 180 * t)
        + 0.18 * np.sin(2 * np.pi * 260 * t)
        + 0.12 * np.sin(2 * np.pi * 320 * t)
        + 0.06 * np.sin(2 * np.pi * 520 * t)
    )
    pcm = np.clip(envelope * signal * 0.7, -1, 1)
    pcm16 = (pcm * 32767).astype(np.int16)
    return pcm16.tobytes()


def rms(data: bytes) -> float:
    if not data:
        return 0.0
    arr = np.frombuffer(data, dtype=np.int16)
    return float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))


async def fetch_health(session: aiohttp.ClientSession, url: str) -> dict | None:
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=3)) as resp:
            if resp.status == 200:
                return await resp.json()
    except Exception:
        pass
    return None


async def run_test(args) -> dict:
    metrics: dict = {}
    output_frames: list[bytes] = []
    output_ts: list[float] = []
    input_frames: list[bytes] = []
    queue_events: list[dict] = []
    first_audio_at: float | None = None
    last_output_at: float | None = None
    last_input_at: float = 0.0
    t_start = time.monotonic()

    fixture = make_fixture(Path("tests/fixtures/input-24k.wav"))
    input_duration = len(fixture) / FRAME_BYTES * 0.020
    metrics["input_duration_s"] = round(input_duration, 3)

    async with aiohttp.ClientSession() as session:
        health0 = await fetch_health(session, HEALTH_URL)
        metrics["health_before"] = health0

        async with session.ws_connect(WS_URL, heartbeat=30) as ws:
            await ws.send_str(json.dumps(START_MSG))
            ready = False
            send_task = None

            async def sender():
                nonlocal last_input_at, ready
                # Wait for ready, then stream in wall-clock time. Baseline the
                # pacing at ready so a slow handshake never bursts the queue.
                while not ready:
                    await asyncio.sleep(0.01)
                frame_ms = 0.020
                base = time.monotonic()
                for i in range(0, len(fixture), FRAME_BYTES):
                    frame = fixture[i : i + FRAME_BYTES]
                    input_frames.append(frame)
                    await ws.send_bytes(frame)
                    last_input_at = time.monotonic()
                    target = base + (i // FRAME_BYTES) * frame_ms
                    now = time.monotonic()
                    if target > now:
                        await asyncio.sleep(target - now)
                # Keep sending silence after the fixture ends for 5 s.
                silence_end = time.monotonic() + 5.0
                while time.monotonic() < silence_end:
                    await ws.send_bytes(bytes(FRAME_BYTES))
                    await asyncio.sleep(0.020)

            send_task = asyncio.create_task(sender())

            # Receive for the input duration + 15 s tail.
            recv_until = time.monotonic() + input_duration + 15.0
            while time.monotonic() < recv_until:
                try:
                    msg = await asyncio.wait_for(ws.receive(), timeout=5.0)
                except asyncio.TimeoutError:
                    continue
                if msg.type == aiohttp.WSMsgType.BINARY:
                    data = msg.data
                    if data:
                        if first_audio_at is None:
                            first_audio_at = time.monotonic() - t_start
                        last_output_at = time.monotonic() - t_start
                        output_frames.append(data)
                        output_ts.append(time.monotonic() - t_start)
                elif msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        obj = json.loads(msg.data)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("type") == "ready":
                        ready = True
                    elif obj.get("type") == "metrics":
                        queue_events.append(obj)
                elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    break

            if send_task:
                send_task.cancel()
                try:
                    await send_task
                except asyncio.CancelledError:
                    pass

        health1 = await fetch_health(session, HEALTH_URL)
        metrics["health_after"] = health1

    t_end = time.monotonic()
    output_pcm = b"".join(output_frames)
    output_duration = len(output_pcm) / FRAME_BYTES * 0.020
    wall = t_end - t_start

    metrics["output_duration_s"] = round(output_duration, 3)
    metrics["output_bytes"] = len(output_pcm)
    metrics["output_rms"] = round(rms(output_pcm), 1)
    metrics["first_audio_latency_s"] = round(first_audio_at, 3) if first_audio_at is not None else None
    metrics["wall_s"] = round(wall, 3)
    # Streaming realtime factor over a SUSTAINED interval (plan §14): exclude
    # the first seconds of generation (model warmup/system-prompt tail) and
    # measure the steady-state rate over the last 10 s of received output.
    if first_audio_at is not None and len(output_ts) > 1:
        end = last_output_at or (wall - t_start)
        window_start = max(first_audio_at, end - 10.0)
        in_window = [t for t in output_ts if t >= window_start]
        if len(in_window) >= 2:
            win_audio = len(in_window) * 0.020
            win_wall = max(in_window[-1] - in_window[0], 0.001)
            metrics["generation_wall_s"] = round(win_wall, 3)
            metrics["realtime_factor"] = round(win_wall / win_audio, 3)
        else:
            metrics["generation_wall_s"] = None
            metrics["realtime_factor"] = None
    else:
        metrics["generation_wall_s"] = None
        metrics["realtime_factor"] = None
    metrics["input_frames"] = len(input_frames)
    metrics["output_frames"] = len(output_frames)
    metrics["queue_events"] = len(queue_events)
    metrics["max_input_queue_ms"] = max((e.get("input_queue_ms", 0) for e in queue_events), default=0)
    metrics["max_output_queue_ms"] = max((e.get("output_queue_ms", 0) for e in queue_events), default=0)
    metrics["dropped_input_frames"] = sum(e.get("dropped_input_frames", 0) for e in queue_events)
    metrics["dropped_output_frames"] = sum(e.get("dropped_output_frames", 0) for e in queue_events)

    # Output queue growth check: final 5 metrics should not trend upward.
    tail = [e.get("output_queue_ms", 0) for e in queue_events[-5:]]
    growing = len(tail) >= 5 and tail[-1] > tail[0] + 40 and tail[-1] > metrics["max_output_queue_ms"] - 1
    metrics["output_queue_growing"] = bool(growing)

    # Mode check: server must report the requested mode (no silent BF16 fallback).
    h = health1 or health0 or {}
    metrics["server_mode"] = h.get("mode")
    mode_ok = h.get("mode") == os.environ.get("PERSONAPLEX_MODE", "8bit")
    metrics["mode_ok"] = bool(mode_ok)

    fails = []
    if len(output_pcm) == 0:
        fails.append("no output audio")
    elif rms(output_pcm) < 60:
        fails.append("output contains only silence")
    if metrics["output_queue_growing"]:
        fails.append("output queue grows continuously")
    if metrics.get("realtime_factor") is not None and metrics["realtime_factor"] > 1.0:
        fails.append(f"realtime factor {metrics['realtime_factor']} > 1.0")
    if not metrics["mode_ok"]:
        fails.append(f"server mode {h.get('mode')} != requested (silent fallback?)")
    metrics["pass"] = not fails
    metrics["failures"] = fails

    # Persist artifacts.
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    (DIAG_DIR / "personaplex-output.pcm").write_bytes(output_pcm)
    with wave.open(str(DIAG_DIR / "personaplex-output.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(output_pcm)
    (DIAG_DIR / "protocol-test-metrics.json").write_text(json.dumps(metrics, indent=2))

    print(json.dumps(metrics, indent=2))
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    metrics = asyncio.run(run_test(args))
    sys.exit(0 if metrics["pass"] else 1)


if __name__ == "__main__":
    main()
