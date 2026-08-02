/**
 * Faithful live-path simulation: real AudioPlayer + stub voice connection.
 * The player runs its real 20ms dispatch loop; the stub connection consumes
 * the prepared packets exactly as the UDP socket would. No flowing drains.
 */
import prism from "prism-media";
import { PersonaSession, FRAME_BYTES } from "./dist/persona-session.js";
import { TransmitPipeline } from "./dist/audio/transmit.js";
import { AudioPlayerStatus } from "@discordjs/voice";
import fs from "node:fs";

const DIAG = process.env.DIAGNOSTICS_DIR || "diagnostics";
const OUT_WAV = `${DIAG}/transmit-repro2.wav`;

// Stub connection: consumes the player's prepared packets.
const consumedPackets = [];
const consumedBins = [];
setInterval(() => { consumedBins.push({ t: Date.now() - t0, n: consumedPackets.length }); }, 1000);
const stubConn = {
  state: { status: "ready" },
  subscribe(player) { player.subscribe(this); }, // mirror VoiceConnection.subscribe
  dispatchAudio() {},
  prepareAudioPacket(pkt) { consumedPackets.push(Buffer.from(pkt)); },
  setSpeaking() {},
  destroy() {},
};

const dec = new prism.opus.Decoder({ rate: 48000, channels: 2, frameSize: 960 });
const decodedPcm = [];
dec.on("data", (d) => decodedPcm.push(d));
let decError = null;
dec.on("error", (e) => { decError = e.message; });

const stateEvents = [];
const encPackets = { n: 0, firstAt: null, lastAt: null };
const pipeline = new TransmitPipeline(stubConn, {
  onOpus: (pkt) => {
    dec.write(pkt);
    encPackets.n++;
    if (encPackets.firstAt === null) encPackets.firstAt = Date.now() - t0;
    encPackets.lastAt = Date.now() - t0;
  },
  onResource: () => {}, // do NOT attach anything; the player consumes
});
pipeline.player.on("stateChange", (o, n) => {
  stateEvents.push(`${(Date.now()-t0).toFixed(0)}ms ${o.status}->${n.status}`);
});

const session = new PersonaSession();
const sr = 24000;
const tone = Buffer.alloc(FRAME_BYTES);
for (let i = 0; i < FRAME_BYTES / 2; i++) {
  tone.writeInt16LE(Math.round(Math.sin(2 * Math.PI * 220 * i / sr) * 0.3 * 32767), i * 2);
}

const t0 = Date.now();
const resWrite = { ok: 0, backpressured: 0 };
const origWrite = pipeline.resampler.write.bind(pipeline.resampler);
pipeline.resampler.write = (d) => {
  const ok = origWrite(d);
  if (ok) resWrite.ok++; else resWrite.backpressured++;
  return ok;
};
let firstAudioAt = null, framesOut = 0;
const metrics = { input_seconds: 15, started_at: new Date().toISOString() };

session.on("ready", async () => {
  for (let i = 0; i < 750; i++) {
    session.pushInputFrame(tone);
    const target = t0 + i * 20;
    const now = Date.now();
    if (target > now) await new Promise((r) => setTimeout(r, target - now));
  }
});
session.on("audio", (frame) => {
  if (firstAudioAt === null) firstAudioAt = Date.now() - t0;
  framesOut++;
  pipeline.pushFrame(frame);
});

pipeline.start();
session.start();
await new Promise((r) => setTimeout(r, 30_000));
session.close();
await pipeline.stop();

const pcm = Buffer.concat(decodedPcm);
fs.writeFileSync(OUT_WAV, wavHeader(pcm, 48000, 2));
fs.writeFileSync(`${DIAG}/transmit-repro2-consumed.opus`, Buffer.concat(consumedPackets.map(p => {
  const b = Buffer.alloc(2); b.writeUInt16LE(p.length, 0);
  return Buffer.concat([b, p]);
})));

metrics.resampler_write_ok = resWrite.ok;
metrics.resampler_write_backpressured = resWrite.backpressured;
metrics.encoder_packets = encPackets.n;
metrics.encoder_first_at_ms = encPackets.firstAt;
metrics.encoder_last_at_ms = encPackets.lastAt;
metrics.consumed_packets = consumedPackets.length;
metrics.consumed_bins = consumedBins;
metrics.consumed_duration_s = (consumedPackets.length * 20) / 1000;
metrics.player_state_changes = stateEvents;
metrics.frames_from_model = framesOut;
metrics.first_audio_ms = firstAudioAt;
metrics.decoder_error = decError;
metrics.wav = OUT_WAV;

// click analysis on consumed packets (decode them)
const dec2 = new prism.opus.Decoder({ rate: 48000, channels: 2, frameSize: 960 });
const consPcm = [];
dec2.on("data", (d) => consPcm.push(d));
for (const p of consumedPackets) dec2.write(p);
setTimeout(() => {
  const all = Buffer.concat(consPcm);
  const frameBytes = 960 * 2 * 2;
  const nFrames = Math.floor(all.length / frameBytes);
  let nonSilent = 0, hardEdges = 0, runs = 0;
  let prevLastL = 0, prevLastR = 0, prevRms = 0, run = 0;
  for (let i = 0; i < nFrames; i++) {
    const f = all.subarray(i * frameBytes, (i + 1) * frameBytes);
    let sumSq = 0, lastL = 0, lastR = 0, firstL = 0, firstR = 0;
    for (let j = 0; j < frameBytes; j += 2) {
      const s = f.readInt16LE(j);
      if (j === 0) firstL = s; if (j === 2) firstR = s;
      sumSq += s * s; lastL = lastR; lastR = s;
    }
    const rms = Math.sqrt(sumSq / (frameBytes / 2));
    if (rms >= 200) nonSilent++;
    const jump = Math.max(Math.abs(firstL - prevLastL), Math.abs(firstR - prevLastR));
    if (jump > 9000 && (rms < 500 || prevRms < 500)) hardEdges++;
    if (rms < 200) run++; else { if (run >= 1) runs++; run = 0; }
    prevRms = rms; prevLastL = lastL; prevLastR = lastR;
  }
  metrics.consumed_frames = nFrames;
  metrics.consumed_duty_pct = nFrames ? Math.round((nonSilent / nFrames) * 100) : 0;
  metrics.consumed_hard_edges = hardEdges;
  metrics.consumed_silence_runs = runs;
  console.log(JSON.stringify(metrics, null, 2));
  process.exit(0);
}, 500);

function wavHeader(p, sampleRate, channels) {
  const h = Buffer.alloc(44);
  h.write("RIFF", 0); h.writeUInt32LE(36 + p.length, 4); h.write("WAVE", 8);
  h.write("fmt ", 12); h.writeUInt32LE(16, 16); h.writeUInt16LE(1, 20);
  h.writeUInt16LE(channels, 22); h.writeUInt32LE(sampleRate, 24);
  h.writeUInt32LE(sampleRate * channels * 2, 28); h.writeUInt16LE(channels * 2, 32);
  h.writeUInt16LE(16, 34); h.write("data", 36); h.writeUInt32LE(p.length, 40);
  return Buffer.concat([h, p]);
}
