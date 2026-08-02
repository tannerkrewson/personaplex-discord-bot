/**
 * Clean live-path repro: NO debug hooks (exactly like the live bot).
 * Real TransmitPipeline + real AudioPlayer + stub connection that captures
 * every packet the player prepares (what would go to Discord).
 */
import prism from "prism-media";
import { PersonaSession, FRAME_BYTES } from "./dist/persona-session.js";
import { TransmitPipeline } from "./dist/audio/transmit.js";
import fs from "node:fs";

const DIAG = process.env.DIAGNOSTICS_DIR || "diagnostics";
const consumedPackets = [];
const consumedBins = [];
const stateEvents = [];
const stubConn = {
  state: { status: "ready" },
  subscribe(player) { player.subscribe(this); },
  dispatchAudio() {},
  prepareAudioPacket(pkt) { consumedPackets.push(Buffer.from(pkt)); },
  setSpeaking() {},
  destroy() {},
};

const t0 = Date.now();
const pipeline = new TransmitPipeline(stubConn); // NO debug hooks — live path
pipeline.player.on("stateChange", (o, n) => {
  stateEvents.push(`${(Date.now()-t0).toFixed(0)}ms ${o.status}->${n.status}`);
});
setInterval(() => { consumedBins.push({ t: (Date.now() - t0).toFixed(0), n: consumedPackets.length }); }, 2000);

const session = new PersonaSession();
const sr = 24000;
const tone = Buffer.alloc(FRAME_BYTES);
for (let i = 0; i < FRAME_BYTES / 2; i++) {
  tone.writeInt16LE(Math.round(Math.sin(2 * Math.PI * 220 * i / sr) * 0.3 * 32767), i * 2);
}
let firstAudioAt = null, framesOut = 0;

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

fs.writeFileSync(`${DIAG}/repro3-consumed.opus`, Buffer.concat(consumedPackets.map(p => {
  const b = Buffer.alloc(2); b.writeUInt16LE(p.length, 0);
  return Buffer.concat([b, p]);
})));
const sizes = {};
for (const p of consumedPackets) { const k = p.length < 100 ? "<100" : p.length < 250 ? "100-250" : "250-400" ; sizes[k] = (sizes[k]||0)+1; }
console.log(JSON.stringify({
  consumed_packets: consumedPackets.length,
  consumed_bins: consumedBins,
  packet_sizes: sizes,
  player_states: stateEvents,
  frames_from_model: framesOut,
  first_audio_ms: firstAudioAt,
}, null, 2));
process.exit(0);
