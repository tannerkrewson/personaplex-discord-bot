/**
 * Transmit-path repro WITHOUT Discord: real PersonaSession + real
 * TransmitPipeline (tick, queue, resampler, Opus encoder) against the live
 * adapter, with the player replaced by a stream consumer. Captures the Opus
 * packets and analyzes the decoded PCM for the artifacts the user heard
 * (hard edges, silence gaps, low duty cycle, click patterns).
 */
import prism from "prism-media";
import { PersonaSession, FRAME_BYTES } from "./dist/persona-session.js";
import { TransmitPipeline } from "./dist/audio/transmit.js";
import fs from "node:fs";

const DIAG = process.env.DIAGNOSTICS_DIR || "diagnostics";
const OUT_WAV = `${DIAG}/transmit-repro.wav`;
const OUT_METRICS = `${DIAG}/transmit-repro-metrics.json`;

const fakeConn = { subscribe() {}, destroy() {} };

const packets = [];
const decodedPcm = [];
let decodedBytes = 0;
let decError = null;

const dec = new prism.opus.Decoder({ rate: 48000, channels: 2, frameSize: 960 });
dec.on("data", (d) => {
  decodedPcm.push(d);
  decodedBytes += d.length;
});
dec.on("error", (e) => { decError = e.message; });

const missedReads = { n: 0 };
const pipeline = new TransmitPipeline(fakeConn, {
  noPlayer: true,
  onOpus: (pkt) => {
    packets.push(pkt);
    packetTimes.push(Date.now() - t0);
    dec.write(pkt);
  },
  onResource: (stream) => {
    // Simulate the AudioPlayer exactly: one pull read every 20 ms.
    setInterval(() => {
      const chunk = stream.read();
      if (chunk) streamBytes.n += chunk.length;
      else missedReads.n++;
    }, 20);
  },
});
// patch resampler.write to observe backpressure
const origWrite = pipeline.resampler.write.bind(pipeline.resampler);
pipeline.resampler.write = (d) => {
  const ok = origWrite(d);
  if (ok) resWrite.ok++; else resWrite.backpressured++;
  return ok;
};

// ---- feed tone input like the protocol test ----
const session = new PersonaSession();
const sr = 24000;
const tone = Buffer.alloc(FRAME_BYTES);
for (let i = 0; i < FRAME_BYTES / 2; i++) {
  const v = Math.round(Math.sin(2 * Math.PI * 220 * i / sr) * 0.3 * 32767);
  tone.writeInt16LE(v, i * 2);
}

const metrics = { input_seconds: 15, started_at: new Date().toISOString() };
const packetTimes = [];
const frameTimes = [];
const streamBytes = { n: 0 };
// track resampler write() return values
const resWrite = { ok: 0, backpressured: 0 };
const t0 = Date.now();
let firstAudioAt = null;
let framesOut = 0;

session.on("ready", async () => {
  const inFrames = 15 * 50;
  for (let i = 0; i < inFrames; i++) {
    session.pushInputFrame(tone);
    const target = t0 + i * 20;
    const now = Date.now();
    if (target > now) await new Promise((r) => setTimeout(r, target - now));
  }
});
session.on("audio", (frame) => {
  if (firstAudioAt === null) firstAudioAt = Date.now() - t0;
  framesOut++;
  frameTimes.push(Date.now() - t0);
  pipeline.pushFrame(frame);
});

pipeline.start();
session.start();

// Also observe packet timestamps to see arrival pattern.
const packetTs = [];
const origOnOpus = pipeline && null; // hooked above

await new Promise((r) => setTimeout(r, 26_000));
session.close();
await pipeline.stop();

// ---- analysis ----
const pcm = Buffer.concat(decodedPcm);
fs.writeFileSync(OUT_WAV, wavHeader(pcm, 48000, 2));
fs.writeFileSync(OUT_METRICS, JSON.stringify(metrics, null, 2));

// Frame-level analysis (20ms frames @ 48k stereo = 3840 bytes)
const frameBytes = 960 * 2 * 2;
const nFrames = Math.floor(pcm.length / frameBytes);
let nonSilent = 0, hardEdges = 0, silenceGaps = 0, maxRms = 0;
let prevRms = 0, prevLastL = 0, prevLastR = 0;
const gapRuns = [];
let run = 0;

for (let i = 0; i < nFrames; i++) {
  const f = pcm.subarray(i * frameBytes, (i + 1) * frameBytes);
  let sumSq = 0;
  const firstL = f.readInt16LE(0), firstR = f.readInt16LE(2);
  let lastL = 0, lastR = 0;
  for (let j = 0; j < frameBytes; j += 2) {
    const s = f.readInt16LE(j);
    sumSq += s * s;
    lastL = lastR;
    lastR = s;
  }
  const rms = Math.sqrt(sumSq / (frameBytes / 2));
  const silent = rms < 200;
  if (!silent) nonSilent++;
  if (rms > maxRms) maxRms = rms;
  // hard edge at boundary: big jump between consecutive samples
  const jump = Math.max(Math.abs(firstL - prevLastL), Math.abs(firstR - prevLastR));
  if (jump > 9000 && (rms < 500 || prevRms < 500)) hardEdges++;
  if (silent) run++;
  else {
    if (run >= 1) gapRuns.push(run); // at least 1 frame of silence between speech
    run = 0;
  }
  prevRms = rms; prevLastL = lastL; prevLastR = lastR;
}
if (run >= 1) gapRuns.push(run);

metrics.packets = packets.length;
metrics.resampler_write_ok = resWrite.ok;
metrics.resampler_write_backpressured = resWrite.backpressured;
metrics.stream_bytes = streamBytes.n;
metrics.missed_player_reads = missedReads.n;
metrics.packet_time_spread = packetTimes.length ? (packetTimes[packetTimes.length-1] - packetTimes[0]) : 0;
// inter-packet gap histogram (ms)
const gaps = {};
for (let i = 1; i < packetTimes.length; i++) {
  const g = Math.round(packetTimes[i] - packetTimes[i-1]);
  gaps[g] = (gaps[g] || 0) + 1;
}
metrics.packet_gap_ms_histogram = gaps;
// frames from model: arrival gap histogram
const fgaps = {};
for (let i = 1; i < frameTimes.length; i++) {
  const g = Math.round(frameTimes[i] - frameTimes[i-1]);
  const b = g <= 25 ? "<=25" : g <= 90 ? "26-90" : g <= 160 ? "91-160" : ">160";
  fgaps[b] = (fgaps[b] || 0) + 1;
}
metrics.model_frame_arrival_gaps_ms = fgaps;
metrics.packets_per_sec = (packets.length / 26).toFixed(1);
metrics.output_frames_model = framesOut;
metrics.first_audio_ms = firstAudioAt;
metrics.decoded_frames = nFrames;
metrics.duty_cycle_pct = nFrames ? Math.round((nonSilent / nFrames) * 100) : 0;
metrics.hard_edges = hardEdges;
metrics.silence_gaps = gapRuns.length;
metrics.gap_frames_histogram = {};
for (const g of gapRuns) metrics.gap_frames_histogram[g] = (metrics.gap_frames_histogram[g] || 0) + 1;
metrics.max_rms = Math.round(maxRms);
metrics.decoder_error = decError;
metrics.wav = OUT_WAV;
console.log(JSON.stringify(metrics, null, 2));
process.exit(0);

function wavHeader(p, sampleRate, channels) {
  const h = Buffer.alloc(44);
  h.write("RIFF", 0); h.writeUInt32LE(36 + p.length, 4); h.write("WAVE", 8);
  h.write("fmt ", 12); h.writeUInt32LE(16, 16); h.writeUInt16LE(1, 20);
  h.writeUInt16LE(channels, 22); h.writeUInt32LE(sampleRate, 24);
  h.writeUInt32LE(sampleRate * channels * 2, 28); h.writeUInt16LE(channels * 2, 32);
  h.writeUInt16LE(16, 34); h.write("data", 36); h.writeUInt32LE(p.length, 40);
  return Buffer.concat([h, p]);
}
