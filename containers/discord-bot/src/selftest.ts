/**
 * Discord audio self-test without a Discord connection.
 *
 * Exercises the exact production codecs, sample rates, resamplers, and model
 * stream used by the live bot:
 *
 *   48k stereo PCM -> Opus encode -> Opus decode -> resample 24k mono
 *   -> protocol adapter -> PersonaPlex -> 24k mono -> resample 48k stereo
 *   -> Opus encode -> Opus decode -> WAV
 *
 * Requires the personaplex + protocol-adapter containers to be running
 * (PERSONAPLEX_URL / PERSONAPLEX_HEALTH_URL). Writes:
 *   diagnostics/discord-roundtrip-output.wav
 *   diagnostics/discord-roundtrip-metrics.json
 */

import { promises as fs } from "node:fs";
import path from "node:path";
import prism from "prism-media";
import { loadConfig } from "./config.js";
import { createLogger } from "./logger.js";
import { Resampler } from "./audio/resampler.js";
import { PersonaSession, FRAME_BYTES, SessionMetrics } from "./persona-session.js";

const log = createLogger("selftest");

const DIAG_DIR = process.env.DIAGNOSTICS_DIR || "diagnostics";
const OUT_WAV = path.join(DIAG_DIR, "discord-roundtrip-output.wav");
const OUT_METRICS = path.join(DIAG_DIR, "discord-roundtrip-metrics.json");

function writeWav(file: string, sampleRate: number, channels: number, pcm: Buffer) {
  const header = Buffer.alloc(44);
  header.write("RIFF", 0);
  header.writeUInt32LE(36 + pcm.length, 4);
  header.write("WAVE", 8);
  header.write("fmt ", 12);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20); // PCM
  header.writeUInt16LE(channels, 22);
  header.writeUInt32LE(sampleRate, 24);
  header.writeUInt32LE(sampleRate * channels * 2, 28);
  header.writeUInt16LE(channels * 2, 32);
  header.writeUInt16LE(16, 34);
  header.write("data", 36);
  header.writeUInt32LE(pcm.length, 40);
  return Buffer.concat([header, pcm]);
}

function gen48kStereo(seconds: number): Buffer {
  const rate = 48000;
  const samples = rate * seconds;
  const pcm = Buffer.alloc(samples * 2 * 2);
  for (let i = 0; i < samples; i++) {
    const t = i / rate;
    const env = 0.5 * (1 + 0.6 * Math.sin(2 * Math.PI * 0.5 * t));
    const v =
      env *
      0.4 *
      (Math.sin(2 * Math.PI * 220 * t) + 0.5 * Math.sin(2 * Math.PI * 330 * t) + 0.25 * Math.sin(2 * Math.PI * 440 * t));
    const s = Math.max(-1, Math.min(1, v));
    const iv = Math.round(s * 32767);
    pcm.writeInt16LE(iv, i * 4);
    pcm.writeInt16LE(iv, i * 4 + 2);
  }
  return pcm;
}

/** Opus-encode PCM and decode it back, producing re-framed PCM. */
function opusRoundtrip(pcm: Buffer): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    const enc = new prism.opus.Encoder({ rate: 48000, channels: 2, frameSize: 960 });
    const dec = new prism.opus.Decoder({ rate: 48000, channels: 2, frameSize: 960 });
    const out: Buffer[] = [];
    let bytes = 0;
    enc.on("data", (opus: Buffer) => {
      // Must be valid 20 ms Opus packets; feed back through the receive decoder.
      dec.write(opus);
    });
    dec.on("data", (d: Buffer) => {
      if (d.length !== 960 * 2 * 2) {
        reject(new Error(`decoded frame not 20ms aligned: ${d.length} bytes`));
        return;
      }
      out.push(d);
      bytes += d.length;
      if (bytes >= pcm.length) {
        enc.destroy();
        dec.destroy();
        resolve(Buffer.concat(out).subarray(0, pcm.length));
      }
    });
    dec.on("error", reject);
    enc.on("error", reject);
    enc.write(pcm);
    enc.end();
  });
}

async function collectResampled(resampler: Resampler, pcm: Buffer, frameBytes: number): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    const out: Buffer[] = [];
    let buf = Buffer.alloc(0);
    const onData = (chunk: Buffer) => {
      buf = Buffer.concat([buf, chunk]);
      while (buf.length >= frameBytes) {
        out.push(buf.subarray(0, frameBytes));
        buf = buf.subarray(frameBytes);
      }
    };
    resampler.stdout.on("data", onData);
    resampler.onExitCb((code) => {
      if (code !== 0) reject(new Error(`ffmpeg exited with ${code}`));
    });
    try {
      resampler.write(pcm);
    } catch (e) {
      reject(e);
      return;
    }
    resampler.endInput();
    // Wait for stdout to flush.
    setTimeout(() => {
      resampler.stdout.off("data", onData);
      if (buf.length) out.push(buf);
      resolve(Buffer.concat(out));
    }, 1500);
  });
}

function sleep(ms: number) {
  return new Promise((r) => setTimeout(r, ms));
}

async function main() {
  const cfg = loadConfig();
  log.info("selftest starting (no Discord contact)");

  const metrics: Record<string, unknown> = {
    started_at: new Date().toISOString(),
    input_duration_s: 10,
    sample_rate: 24000,
    frame_bytes: FRAME_BYTES,
  };

  // ---- 1. Generate 48k stereo PCM, Opus roundtrip through prod codecs ----
  const srcPcm = gen48kStereo(10);
  metrics["input_pcm_bytes"] = srcPcm.length;
  const decoded = await opusRoundtrip(srcPcm);
  metrics["opus_roundtrip_ok"] = true;
  metrics["opus_roundtrip_bytes"] = decoded.length;

  // ---- 4. Resample to 24k mono (receive path resampler) ----
  const down = new Resampler({ inRate: 48000, inChannels: 2, outRate: 24000, outChannels: 1 });
  const mono24 = await collectResampled(down, decoded, FRAME_BYTES);
  down.close();
  const inFrames = mono24.length / FRAME_BYTES;
  metrics["input_frames"] = inFrames;
  metrics["input_frames_20ms_aligned"] = mono24.length % FRAME_BYTES === 0;
  log.info("input: %d frames of 24k mono", inFrames);

  // ---- 5/6. Send through the protocol adapter, receive PersonaPlex ----
  const session = new PersonaSession();
  const outputFrames: Buffer[] = [];
  const metricsEvents: SessionMetrics[] = [];
  const t0 = Date.now();
  let firstAudioAt: number | null = null;

  session.on("ready", async () => {
    log.info("session ready; streaming input frames in wall-clock time");
    const frameMs = 20;
    for (let i = 0; i < inFrames; i++) {
      const frame = mono24.subarray(i * FRAME_BYTES, (i + 1) * FRAME_BYTES);
      session.pushInputFrame(frame);
      const now = Date.now();
      const target = t0 + i * frameMs;
      if (target > now) await sleep(target - now);
    }
  });
  session.on("audio", (frame) => {
    if (firstAudioAt === null) firstAudioAt = Date.now() - t0;
    outputFrames.push(frame);
  });
  session.on("metrics", (m) => metricsEvents.push(m));
  session.start();

  // Collect for 20 s after start (10 s input + 10 s tail).
  await sleep(20_000);
  session.close();

  metrics["first_audio_latency_ms"] = firstAudioAt;
  metrics["output_frames"] = outputFrames.length;
  metrics["output_duration_s"] = (outputFrames.length * 20) / 1000;
  metrics["output_bytes"] = outputFrames.reduce((a, f) => a + f.length, 0);
  metrics["output_20ms_aligned"] = outputFrames.every((f) => f.length === FRAME_BYTES);
  metrics["queue_events"] = metricsEvents.length;
  const maxInQ = Math.max(0, ...metricsEvents.map((m) => m.input_queue_ms ?? 0));
  const maxOutQ = Math.max(0, ...metricsEvents.map((m) => m.output_queue_ms ?? 0));
  metrics["max_input_queue_ms"] = maxInQ;
  metrics["max_output_queue_ms"] = maxOutQ;
  metrics["queues_bounded"] = maxInQ <= 200 + 20 && maxOutQ <= 300 + 40;
  metrics["dropped_input_frames"] = metricsEvents.reduce((a, m) => a + (m.dropped_input_frames ?? 0), 0);
  metrics["dropped_output_frames"] = metricsEvents.reduce((a, m) => a + (m.dropped_output_frames ?? 0), 0);

  if (outputFrames.length === 0) {
    metrics["pass"] = false;
    metrics["reason"] = "no output audio from PersonaPlex";
    await fs.mkdir(DIAG_DIR, { recursive: true });
    await fs.writeFile(OUT_METRICS, JSON.stringify(metrics, null, 2));
    console.log(JSON.stringify(metrics, null, 2));
    process.exit(1);
  }

  // ---- 7/8/9. Output -> 48k stereo -> Opus encode -> decode -> WAV ----
  const outPcm24 = Buffer.concat(outputFrames);
  const up = new Resampler({ inRate: 24000, inChannels: 1, outRate: 48000, outChannels: 2 });
  const pcm48 = await collectResampled(up, outPcm24, 960 * 2 * 2);
  up.close();
  const finalDecoded = await opusRoundtrip(pcm48);
  metrics["final_opus_roundtrip_ok"] = true;

  // RMS check (non-silence detection).
  let sumSq = 0;
  let n = 0;
  for (let i = 0; i < finalDecoded.length; i += 2) {
    const s = finalDecoded.readInt16LE(i);
    sumSq += s * s;
    n++;
  }
  const rms = n ? Math.sqrt(sumSq / n) : 0;
  metrics["output_rms"] = Math.round(rms);
  metrics["output_non_silent"] = rms > 200; // ~ -40 dBFS threshold
  metrics["pass"] = Boolean(
    metrics["output_non_silent"] && metrics["output_20ms_aligned"] && metrics["queues_bounded"],
  );

  await fs.mkdir(DIAG_DIR, { recursive: true });
  await fs.writeFile(OUT_WAV, writeWav(OUT_WAV, 48000, 2, finalDecoded));
  await fs.writeFile(OUT_METRICS, JSON.stringify(metrics, null, 2));
  log.info("wrote %s and %s", OUT_WAV, OUT_METRICS);
  console.log(JSON.stringify(metrics, null, 2));
  process.exit(metrics["pass"] ? 0 : 1);
}

main().catch((e) => {
  console.error("selftest failed:", e);
  process.exit(1);
});
