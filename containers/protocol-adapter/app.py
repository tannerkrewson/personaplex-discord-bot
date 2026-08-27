"""
PersonaPlex protocol adapter.

Presents a stable raw-PCM WebSocket API to the Discord bot:

    ws://protocol-adapter:8765/session

  * On connect the bot sends one JSON "start" message (voice, text_prompt,
    seed, sample rates, channels, format).
  * Binary bot -> adapter messages are raw 24 kHz mono s16le PCM
    (960 bytes = 20 ms frames).
  * Binary adapter -> bot messages are raw 24 kHz mono s16le PCM.
  * JSON adapter -> bot messages carry status / text tokens / metrics.

The adapter owns the conversion to the native PersonaPlex WebSocket protocol
(Opus at 24 kHz, kind-byte framing, /api/chat) using the same client behavior
as NVIDIA's reference implementation and the LiveKit NVIDIA plugin
(livekit-plugins-nvidia[personaplex], MIT).

It maintains a continuous stream: when the bot has no active speaker it sends
silence frames to the model so the codec state stays warm, it never finalizes
a turn after each packet, queues are bounded (drop OLDEST frames when
overloaded), and latency cannot grow without bound.

Copyright: MIT.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections import deque
from urllib.parse import quote, urlencode

import aiohttp
import numpy as np
import sphn

log = logging.getLogger("protocol-adapter")

SAMPLE_RATE = 24000
NUM_CHANNELS = 1
FRAME_BYTES = 960          # 20 ms of s16le mono @ 24 kHz
FRAME_SAMPLES = 480
OPUS_FRAME_SAMPLES = 1920  # 80 ms — Opus/mimi frame

# Message kind bytes (native PersonaPlex protocol)
MSG_HANDSHAKE = 0x00
MSG_AUDIO = 0x01
MSG_TEXT = 0x02

NATIVE_URL = os.environ.get("PERSONAPLEX_URL", "ws://personaplex:8998")
NATIVE_HEALTH_URL = os.environ.get("PERSONAPLEX_HEALTH_URL", "http://personaplex:9000")
NATIVE_VOICE = os.environ.get("PERSONAPLEX_VOICE", "NATF2")
NATIVE_TEXT_PROMPT = os.environ.get(
    "PERSONAPLEX_TEXT_PROMPT",
    "You are a casual, friendly conversational companion.",
)
NATIVE_SEED = int(os.environ.get("PERSONAPLEX_SEED", "42424242"))

INPUT_QUEUE_MS = 200    # 10 frames
OUTPUT_QUEUE_MS = 300   # 15 frames
INPUT_QUEUE_FRAMES = INPUT_QUEUE_MS // 20
OUTPUT_QUEUE_FRAMES = OUTPUT_QUEUE_MS // 20

INITIAL_RETRY_DELAY = 1.0
MAX_RETRY_DELAY = 30.0

STATE = {
    "active_sessions": 0,
    "native_connected": False,
    "started_at": time.time(),
    "total_sessions": 0,
}


class Session:
    def __init__(self, ws: aiohttp.ClientWebSocketResponse | aiohttp.web.WebSocketResponse):
        self.bot_ws = ws
        self.input_q: deque[bytes] = deque(maxlen=INPUT_QUEUE_FRAMES)
        self.output_q: deque[tuple[bytes, float]] = deque(maxlen=OUTPUT_QUEUE_FRAMES)
        # Outbound OGG pages to the native server, decoupled from the encoder
        # so network backpressure (server busy computing) never stalls input
        # consumption. Bounded: drop OLDEST pages when the model can't keep up.
        self.out_q: deque[bytes] = deque(maxlen=8)  # ~640 ms of audio
        self.dropped_out_pages = 0
        self.dropped_input = 0
        self.dropped_output = 0
        self.native_ws: aiohttp.ClientWebSocketResponse | None = None
        self.native_task: asyncio.Task | None = None
        self.encoder_task: asyncio.Task | None = None
        self.native_sender_task: asyncio.Task | None = None
        self.native_reader_task: asyncio.Task | None = None
        self.bot_sender_task: asyncio.Task | None = None
        self.metrics_task: asyncio.Task | None = None
        self.closed = asyncio.Event()
        self.start_cfg: dict | None = None
        self.ready_sent = asyncio.Event()
        self.native_ready = asyncio.Event()
        self.model_step_times: deque[float] = deque(maxlen=32)
        self.started_at = time.time()
        self.last_audio_out_ts: float | None = None
        self.pcm_inbuf = bytearray()
        self.pcm_outbuf = bytearray()
        self.opus_writer: sphn.OpusStreamWriter | None = None
        self.opus_reader: sphn.OpusStreamReader | None = None

    # -- helpers -----------------------------------------------------------

    def feed_input(self, data: bytes):
        if len(self.input_q) >= INPUT_QUEUE_FRAMES:
            self.input_q.popleft()
            self.dropped_input += 1
        self.input_q.append(data)

    def feed_output(self, frame: bytes):
        if len(self.output_q) >= OUTPUT_QUEUE_FRAMES:
            self.output_q.popleft()
            self.dropped_output += 1
        self.output_q.append((frame, time.time()))

    def metrics(self) -> dict:
        now = time.time()
        out_age = 0.0
        if self.output_q:
            out_age = (now - self.output_q[0][1]) * 1000
        step = 0.0
        if self.model_step_times:
            step = sum(self.model_step_times) / len(self.model_step_times) * 1000
        return {
            "type": "metrics",
            "input_queue_ms": len(self.input_q) * 20,
            "output_queue_ms": max(0, out_age),
            "model_step_ms": round(step, 1),
            "dropped_input_frames": self.dropped_input,
            "dropped_output_frames": self.dropped_output,
            "dropped_out_pages": self.dropped_out_pages,
            "uptime_s": round(now - self.started_at, 1),
        }

    # -- native connection -------------------------------------------------

    def build_native_url(self) -> str:
        cfg = self.start_cfg or {}
        voice = cfg.get("voice") or NATIVE_VOICE
        prompt = cfg.get("text_prompt") or NATIVE_TEXT_PROMPT
        seed = cfg.get("seed")
        if seed is None:
            seed = NATIVE_SEED
        params = {
            "voice_prompt": f"{voice}.pt",
            "text_prompt": prompt,
        }
        params["seed"] = str(seed)
        query = urlencode(params, quote_via=quote)
        base = NATIVE_URL.rstrip("/")
        return f"{base}/api/chat?{query}"

    async def connect_native(self):
        retry = INITIAL_RETRY_DELAY
        session = aiohttp.ClientSession()
        try:
            while not self.closed.is_set():
                try:
                    url = self.build_native_url()
                    log.info("connecting native %s", url.split("?")[0])
                    self.native_ws = await session.ws_connect(url, heartbeat=30)
                    STATE["native_connected"] = True
                    self.opus_writer = sphn.OpusStreamWriter(SAMPLE_RATE)
                    self.opus_reader = sphn.OpusStreamReader(SAMPLE_RATE)
                    return session
                except Exception as e:
                    STATE["native_connected"] = False
                    log.warning("native connect failed: %s; retry in %.1fs", e, retry)
                    if self.closed.is_set():
                        break
                    await asyncio.sleep(retry)
                    retry = min(retry * 2, MAX_RETRY_DELAY)
            await session.close()
            return None
        except asyncio.CancelledError:
            await session.close()
            raise

    # -- tasks -------------------------------------------------------------

    async def _encoder_tick(self) -> None:
        frame = None
        if self.input_q:
            frame = self.input_q.popleft()
        else:
            frame = bytes(FRAME_BYTES)  # silence
        self.pcm_inbuf += frame
        while len(self.pcm_inbuf) >= FRAME_BYTES:
            chunk = self.pcm_inbuf[:FRAME_BYTES]
            del self.pcm_inbuf[:FRAME_BYTES]
            pcm = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
            self.opus_writer.append_pcm(pcm)
            opus = self.opus_writer.read_bytes()
            if opus:
                if len(self.out_q) >= self.out_q.maxlen:
                    self.out_q.popleft()
                    self.dropped_out_pages += 1
                self.out_q.append(bytes([MSG_AUDIO]) + opus)

    async def encoder_loop(self):
        """Pop bot PCM frames (or silence) on a 20 ms cadence, encode to Opus,
        send to the native server. Keeps the model stream continuous.

        Uses the sphn 0.1 API (append_pcm buffers, read_bytes drains) — the
        same sphn version the native server uses; 0.2.x opus packets do NOT
        decode in the server's 0.1.x reader.

        CRITICAL: waits for the native handshake before sending anything.
        The server's ``is_alive()`` polling consumes WS messages during
        system-prompt loading; if we sent the OGG header page early it would
        be eaten and the server's OGG reader would die on the headerless
        stream ("sending on a closed channel").
        """
        next_deadline = time.monotonic()
        while not self.closed.is_set():
            if not self.native_ready.is_set():
                await asyncio.sleep(0.005)
                continue
            now = time.monotonic()
            if now < next_deadline:
                await asyncio.sleep(next_deadline - now)
                continue
            next_deadline += 0.020
            if next_deadline < time.monotonic() - 0.050:
                next_deadline = time.monotonic() + 0.020  # drift correction
            try:
                await self._encoder_tick()
            except Exception as e:
                log.exception("encoder tick failed: %s", e)
                return

    async def _encoder_tick(self) -> None:
        frame = None
        if self.input_q:
            frame = self.input_q.popleft()
        else:
            frame = bytes(FRAME_BYTES)  # silence
        self.pcm_inbuf += frame
        while len(self.pcm_inbuf) >= FRAME_BYTES:
            chunk = self.pcm_inbuf[:FRAME_BYTES]
            del self.pcm_inbuf[:FRAME_BYTES]
            pcm = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
            self.opus_writer.append_pcm(pcm)
            opus = self.opus_writer.read_bytes()
            if opus:
                if len(self.out_q) >= self.out_q.maxlen:
                    self.out_q.popleft()
                    self.dropped_out_pages += 1
                self.out_q.append(bytes([MSG_AUDIO]) + opus)

    async def native_sender_loop(self):
        """Drain the outbound page queue to the native server. May block on
        network backpressure; the encoder is decoupled so it never stalls."""
        while not self.closed.is_set():
            if not self.out_q or not self.native_ws or self.native_ws.closed:
                await asyncio.sleep(0.005)
                continue
            msg = self.out_q.popleft()
            try:
                await self.native_ws.send_bytes(msg)
            except Exception as e:
                log.warning("native send failed: %s", e)
                return

    async def native_reader_loop(self):
        """Read native messages: decode Opus audio to PCM frames for the bot;
        forward text tokens and handshake as JSON."""
        ws = self.native_ws
        while not self.closed.is_set() and ws and not ws.closed:
            try:
                msg = await ws.receive()
            except Exception as e:
                log.warning("native receive failed: %s", e)
                break
            if msg.type == aiohttp.WSMsgType.BINARY:
                data = msg.data
                if not data:
                    continue
                kind = data[0]
                payload = data[1:]
                try:
                    if kind == MSG_HANDSHAKE:
                        self.native_ready.set()
                        if not self.ready_sent.is_set():
                            await self.bot_ws.send_str(
                                json.dumps({"type": "ready", "sample_rate": SAMPLE_RATE})
                            )
                            self.ready_sent.set()
                    elif kind == MSG_AUDIO:
                        t0 = time.time()
                        self.opus_reader.append_bytes(payload)
                        pcm_f = self.opus_reader.read_pcm()
                        if pcm_f is not None and len(pcm_f):
                            pcm_i = np.clip(pcm_f * 32768.0, -32768, 32767).astype(np.int16)
                            self.pcm_outbuf += pcm_i.tobytes()
                            while len(self.pcm_outbuf) >= FRAME_BYTES:
                                fr = bytes(self.pcm_outbuf[:FRAME_BYTES])
                                del self.pcm_outbuf[:FRAME_BYTES]
                                self.feed_output(fr)
                            self.last_audio_out_ts = time.time()
                            self.model_step_times.append(time.time() - t0)
                    elif kind == MSG_TEXT:
                        text = payload.decode("utf-8", "replace")
                        if text and not (len(text) == 1 and ord(text) in (0, 3)):
                            await self.bot_ws.send_str(json.dumps({"type": "text", "text": text}))
                    else:
                        log.debug("ignoring native message kind 0x%02x", kind)
                except Exception as e:
                    log.warning("native message handling failed: %s", e)
            elif msg.type in (
                aiohttp.WSMsgType.CLOSED,
                aiohttp.WSMsgType.CLOSE,
                aiohttp.WSMsgType.ERROR,
            ):
                log.info("native connection closed (code=%s)", ws.close_code)
                break
        STATE["native_connected"] = False

    async def bot_sender_loop(self):
        while not self.closed.is_set():
            if not self.output_q:
                await asyncio.sleep(0.005)
                continue
            frame, _ = self.output_q.popleft()
            try:
                await self.bot_ws.send_bytes(frame)
            except Exception as e:
                log.warning("bot send failed: %s", e)
                return

    async def metrics_loop(self):
        while not self.closed.is_set():
            await asyncio.sleep(1.0)
            try:
                await self.bot_ws.send_str(json.dumps(self.metrics()))
            except Exception:
                return

    async def run(self):
        STATE["active_sessions"] += 1
        STATE["total_sessions"] += 1
        try:
            # CRITICAL: read the bot's start message BEFORE connecting to the
            # native server. voice/text_prompt/seed come from it; connecting
            # first would silently build the native URL from the adapter
            # defaults (the bug that made /persona and /voice no-ops).
            start_msg = None
            async for msg in self.bot_ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        obj = json.loads(msg.data)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("type") == "start":
                        start_msg = obj
                        break
                    if obj.get("type") == "close":
                        return
                elif msg.type in (
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.ERROR,
                ):
                    return
            if start_msg is None:
                return
            self.start_cfg = start_msg
            log.info(
                "session start voice=%s seed=%s",
                start_msg.get("voice"), start_msg.get("seed"),
            )
            http_session = await self.connect_native()
            if http_session is None:
                return
            self.encoder_task = asyncio.create_task(self.encoder_loop())
            self.native_sender_task = asyncio.create_task(self.native_sender_loop())
            self.native_reader_task = asyncio.create_task(self.native_reader_loop())
            self.bot_sender_task = asyncio.create_task(self.bot_sender_loop())
            self.metrics_task = asyncio.create_task(self.metrics_loop())

            # Read the remaining bot messages (binary audio frames + close).
            try:
                async for msg in self.bot_ws:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        try:
                            obj = json.loads(msg.data)
                        except json.JSONDecodeError:
                            continue
                        if obj.get("type") == "close":
                            break
                    elif msg.type == aiohttp.WSMsgType.BINARY:
                        data = msg.data
                        # Frame arbitrary binary into 20 ms (960-byte) frames.
                        for off in range(0, len(data), FRAME_BYTES):
                            frame = data[off : off + FRAME_BYTES]
                            if len(frame) < FRAME_BYTES:
                                frame = frame + bytes(FRAME_BYTES - len(frame))
                            self.feed_input(frame)
                    elif msg.type in (
                        aiohttp.WSMsgType.CLOSED,
                        aiohttp.WSMsgType.CLOSE,
                        aiohttp.WSMsgType.ERROR,
                    ):
                        break
            finally:
                self.closed.set()
                for t in (self.encoder_task, self.native_sender_task, self.native_reader_task,
                          self.bot_sender_task, self.metrics_task):
                    if t:
                        t.cancel()
                for t in (self.encoder_task, self.native_sender_task, self.native_reader_task,
                          self.bot_sender_task, self.metrics_task):
                    if t:
                        try:
                            await t
                        except (asyncio.CancelledError, Exception):
                            pass
                if self.native_ws and not self.native_ws.closed:
                    await self.native_ws.close()
                await http_session.close()
        finally:
            STATE["active_sessions"] -= 1
            log.info("session ended (dropped in=%d out=%d)", self.dropped_input, self.dropped_output)


async def handle_session(request):
    ws = aiohttp.web.WebSocketResponse(heartbeat=30)
    await ws.prepare(request)
    log.info("bot connected from %s", request.remote)
    sess = Session(ws)
    await sess.run()
    return ws


async def handle_healthz(request):
    from aiohttp import web
    return web.json_response({
        "status": "ok" if STATE["native_connected"] else "degraded",
        "active_sessions": STATE["active_sessions"],
        "total_sessions": STATE["total_sessions"],
        "native_connected": STATE["native_connected"],
        "native_url": NATIVE_URL,
        "uptime_s": round(time.time() - STATE["started_at"], 1),
    })


async def main():
    from aiohttp import web

    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "info").upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    log.info("protocol-adapter starting; native=%s", NATIVE_URL)

    app = web.Application()
    app.router.add_get("/session", handle_session)
    app.router.add_get("/", handle_healthz)

    # Keep health checks separate from the session endpoint.
    health_app = web.Application()
    health_app.router.add_get("/healthz", handle_healthz)
    health_app.router.add_get("/", handle_healthz)

    # Native server reachability monitor (for /healthz) — uses the
    # personaplex HTTP health endpoint, never opens model sessions.
    async def native_monitor():
        probe = aiohttp.ClientSession()
        try:
            while True:
                try:
                    async with probe.get(
                        f"{NATIVE_HEALTH_URL}/healthz",
                        timeout=aiohttp.ClientTimeout(total=3),
                    ) as resp:
                        STATE["native_connected"] = resp.status == 200
                except Exception:
                    STATE["native_connected"] = False
                await asyncio.sleep(5)
        except asyncio.CancelledError:
            await probe.close()
            raise

    monitor = asyncio.create_task(native_monitor())
    try:
        await asyncio.gather(
            web._run_app(app, host="0.0.0.0", port=8765, print=None),
            web._run_app(health_app, host="0.0.0.0", port=8766, print=None),
        )
    finally:
        monitor.cancel()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
