import { Transform } from "node:stream";
import prism from "prism-media";
import WebSocket from "ws";
import { loadConfig, missingDiscordCredentials } from "./config.js";
import { createLogger } from "./logger.js";
import { checkFfmpeg } from "./audio/resampler.js";
import { FRAME_BYTES } from "./persona-session.js";
import { Bot } from "./bot.js";

const log = createLogger("index");

const READY_MESSAGE =
  "Discord integration is ready. Set DISCORD_TOKEN, DISCORD_CLIENT_ID, and DISCORD_GUILD_ID in .env.";

/** 1. Validate codec dependencies with a real Opus encode/decode roundtrip. */
async function checkCodecs(): Promise<{ ok: boolean; details: string[] }> {
  const details: string[] = [];
  const ff = checkFfmpeg();
  details.push(ff.ok ? `ffmpeg: ${ff.version ?? "ok"}` : `ffmpeg: MISSING (${ff.error})`);

  try {
    const encoder = new prism.opus.Encoder({ rate: 48000, channels: 2, frameSize: 960 });
    const decoder = new prism.opus.Decoder({ rate: 48000, channels: 2, frameSize: 960 });
    const pcm = Buffer.alloc(960 * 2 * 2, 0); // 20 ms silence, 48k stereo
    await new Promise<void>((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error("opus roundtrip timeout")), 5000);
      encoder.on("data", (opus: Buffer) => {
        decoder.write(opus);
      });
      decoder.on("data", (out: Buffer) => {
        if (out.length === pcm.length) {
          clearTimeout(timer);
          resolve();
        }
      });
      decoder.on("error", reject);
      encoder.write(pcm);
    });
    encoder.destroy();
    decoder.destroy();
    details.push("opus encoder/decoder: ok (48 kHz stereo roundtrip)");
    return { ok: ff.ok, details };
  } catch (e) {
    details.push(`opus: FAILED (${(e as Error).message})`);
    return { ok: false, details };
  }
}

/** 2+3. Resolve the adapter and run a short transport check. */
async function checkAdapter(): Promise<{ ok: boolean; details: string[]; health?: Record<string, unknown> }> {
  const cfg = loadConfig();
  const details: string[] = [];

  // HTTP health of the adapter.
  let health: Record<string, unknown> | undefined;
  try {
    const resp = await fetch(`${cfg.PERSONAPLEX_HEALTH_URL}/healthz`, { signal: AbortSignal.timeout(5000) });
    health = (await resp.json()) as Record<string, unknown>;
    details.push(`adapter health: ${resp.status} native_connected=${health.native_connected}`);
  } catch (e) {
    details.push(`adapter health endpoint unreachable (${(e as Error).message})`);
  }

  // WS session + start + ready + silence frames + metrics.
  try {
    await new Promise<void>((resolve, reject) => {
      const ws = new WebSocket(cfg.PERSONAPLEX_URL);
      const timer = setTimeout(() => {
        ws.terminate();
        reject(new Error("adapter session handshake timeout"));
      }, 10_000);
      let gotReady = false;
      let gotMetrics = false;
      ws.on("open", () => {
        ws.send(
          JSON.stringify({
            type: "start",
            input_sample_rate: 24000,
            input_channels: 1,
            output_sample_rate: 24000,
            output_channels: 1,
            sample_format: "s16le",
            voice: cfg.PERSONAPLEX_VOICE,
            text_prompt: cfg.PERSONAPLEX_TEXT_PROMPT,
            seed: cfg.PERSONAPLEX_SEED,
          }),
        );
        // A short burst of silence frames to prove the transport.
        const burst = Buffer.alloc(FRAME_BYTES * 20);
        ws.send(burst);
      });
      ws.on("message", (data, isBinary) => {
        if (isBinary) return;
        try {
          const obj = JSON.parse((data as Buffer).toString("utf8"));
          if (obj.type === "ready") {
            gotReady = true;
            details.push("adapter session: ready (transport ok)");
          }
          if (obj.type === "metrics") {
            gotMetrics = true;
            details.push(`adapter metrics: ${JSON.stringify(obj)}`);
          }
          if (gotReady && gotMetrics) {
            clearTimeout(timer);
            ws.close();
            resolve();
          }
        } catch {
          /* ignore */
        }
      });
      ws.on("error", (e) => reject(new Error(`adapter ws error: ${e.message}`)));
      ws.on("close", () => {
        if (gotReady) {
          clearTimeout(timer);
          resolve();
        } else {
          reject(new Error("adapter ws closed before ready"));
        }
      });
    });
    return { ok: true, details, health };
  } catch (e) {
    details.push(`adapter session FAILED (${(e as Error).message})`);
    return { ok: false, details, health };
  }
}

async function main() {
  const cfg = loadConfig();
  log.info("persona-plex-discord-bot starting");

  const codecs = await checkCodecs();
  for (const d of codecs.details) log.info("deps: %s", d);

  if (missingDiscordCredentials(cfg)) {
    // Expected no-credentials state. Everything below is best-effort
    // diagnostics; none of it is fatal.
    log.info("Discord credentials not set — running readiness checks");

    const adapter = await checkAdapter();
    for (const d of adapter.details) {
      if (adapter.ok) log.info("adapter: %s", d);
      else log.warn("adapter: %s", d);
    }
    if (adapter.health) {
      log.info(
        "model health: mode=%s gpu=%s vram_allocated_gib=%s vram_reserved_gib=%s sessions=%s",
        adapter.health.mode ?? "?",
        adapter.health.gpu_name ?? "?",
        adapter.health.vram_allocated_gib ?? "?",
        adapter.health.vram_reserved_gib ?? "?",
        adapter.health.active_ws_sessions ?? "?",
      );
    } else {
      log.warn("model health: unavailable (adapter unreachable)");
    }

    console.log("\n" + READY_MESSAGE + "\n");
    process.exit(0);
  }

  // Full bot mode.
  const bot = new Bot();
  await bot.start();
  log.info("bot is running (Ctrl+C to stop)");
}

main().catch((e) => {
  log.fatal({ err: (e as Error).stack }, "fatal startup error");
  process.exit(1);
});
