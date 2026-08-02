import prism from "prism-media";
import fs from "node:fs";
const data = fs.readFileSync("/diagnostics/repro3-consumed.opus");
const pkts = [];
let i = 0;
while (i < data.length) {
  const n = data.readUInt16LE(i);
  pkts.push(data.subarray(i+2, i+2+n));
  i += 2 + n;
}
const dec = new prism.opus.Decoder({ rate: 48000, channels: 2, frameSize: 960 });
const out = [];
dec.on("data", (d) => out.push(d));
for (const p of pkts) dec.write(p);
setTimeout(() => {
  const pcm = Buffer.concat(out);
  fs.writeFileSync("/diagnostics/repro3-consumed.wav", wav(pcm, 48000, 2));
  console.log("decoded", pcm.length, "bytes =", (pcm.length/2/48000).toFixed(1), "s");
}, 800);
function wav(p, sr, ch) {
  const h = Buffer.alloc(44);
  h.write("RIFF",0); h.writeUInt32LE(36+p.length,4); h.write("WAVE",8); h.write("fmt ",12);
  h.writeUInt32LE(16,16); h.writeUInt16LE(1,20); h.writeUInt16LE(ch,22); h.writeUInt32LE(sr,24);
  h.writeUInt32LE(sr*ch*2,28); h.writeUInt16LE(ch*2,32); h.writeUInt16LE(16,34); h.write("data",36);
  h.writeUInt32LE(p.length,40); return Buffer.concat([h,p]);
}
