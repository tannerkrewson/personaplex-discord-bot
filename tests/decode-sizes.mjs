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
const sizes = { speech: pkts.filter(p => p.length > 100).length, silence: pkts.filter(p => p.length <= 100).length };
console.log("speech-size packets:", sizes.speech, "silence:", sizes.silence);
for (const fs_ of [960, 1920, 2880, 5760]) {
  const dec = new prism.opus.Decoder({ rate: 48000, channels: 2, frameSize: fs_ });
  let bytes = 0, err = null;
  dec.on("data", (d) => { bytes += d.length; });
  dec.on("error", (e) => { err = e.message; });
  for (const p of pkts) dec.write(p);
  setTimeout(() => {
    console.log(`frameSize=${fs_} (${fs_/48}ms): decoded ${bytes} bytes = ${(bytes/4/48000).toFixed(2)}s err=${err}`);
  }, 300);
}
setTimeout(() => process.exit(0), 1000);
