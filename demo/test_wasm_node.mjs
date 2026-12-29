#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, "..");

// Load g2p_data.js + xz_wake_wasm.js into globalThis just like a browser
globalThis.window = globalThis;
vm.runInThisContext(fs.readFileSync(path.join(__dirname, "g2p_data.js"), "utf8"));
vm.runInThisContext(fs.readFileSync(path.join(__dirname, "xz_wake_wasm.js"), "utf8"));

const { XzWakeWasmEngine, tokenizeWakeWord, recommendThreshold } = globalThis.XzWake;

function readWavInt16(wavPath) {
  const buf = fs.readFileSync(wavPath);
  let off = 12;
  while (off + 8 <= buf.length) {
    const id = buf.toString("ascii", off, off + 4);
    const sz = buf.readUInt32LE(off + 4);
    if (id === "data") {
      const n = Math.floor(Math.min(sz, buf.length - (off + 8)) / 2);
      const out = new Int16Array(n);
      for (let i = 0; i < n; i++) out[i] = buf.readInt16LE(off + 8 + i * 2);
      return out;
    }
    off += 8 + sz + (sz & 1);
  }
  throw new Error(`No data chunk in ${wavPath}`);
}

const wasmBytes = fs.readFileSync(path.join(__dirname, "xiaozhi_wake.wasm"));
const engine = await XzWakeWasmEngine.load(wasmBytes);

// Verify tokenizer on Chinese, pinyin, English, and explicit overrides
for (const sample of ["你好小智", "小贝壳", "嗨小智", "Hey Nova", "Hi Alexa", "Hey Jarvis=HH EY JH AA R V IH S"]) {
  const t = tokenizeWakeWord(sample);
  const rec = recommendThreshold(t.tokens, false);
  console.log(`Tokenize '${sample}' -> [${t.tokenNames.join(" ")}] thr=${rec.threshold.toFixed(2)}`);
  if (t.tokens.length === 0) throw new Error(`Empty tokens for ${sample}`);
}

const cases = process.argv.slice(2);
if (cases.length === 0) {
  // Quick smoke test on both staged models
  for (const fn of ["xzwk-v1-small.xzwk", "xzwk-v1-tiny.xzwk"]) {
    const modelBytes = fs.readFileSync(path.join(root, "models", fn));
    const info = engine.initModel(modelBytes);
    console.log(`[PASS] WASM loaded ${fn}:`, info);
  }
  process.exit(0);
}

// Replay mode: node test_wasm_node.mjs <model.xzwk> <wav> <is_tiny:0|1>
const [modelPath, wavPath, isTinyArg] = cases;
const isTiny = isTinyArg === "1";
const modelBytes = fs.readFileSync(modelPath);
const info = engine.initModel(modelBytes, {
  minPcmPeak: isTiny ? 600 : 500,
  crossHeadAlpha: isTiny ? 0.35 : 0.30,
});
console.log(`Model info:`, info);

const kwDefs = [
  "小贝壳", "嗨小智", "你好小智", "早上好小智",
  "Hey Nova=HH EY N OW V AH",
  "Hey Jarvis=HH EY JH AA R V IH S",
  "Hi Alexa=HH AY AH L EH K S AH",
].map((s) => {
  const t = tokenizeWakeWord(s);
  const rec = recommendThreshold(t.tokens, isTiny);
  return { ...t, threshold: rec.threshold, enabled: true };
});
engine.setKeywords(kwDefs, false); // disable fuzzy alternates for exact native parity check

const pcm = readWavInt16(wavPath);
const t0 = performance.now();
for (let off = 0; off + 320 <= pcm.length; off += 320) {
  const r = engine.feed(pcm.subarray(off, off + 320));
  if (r.triggered) {
    const h = r.triggered;
    const sec = ((off + 320) / 16000).toFixed(2).padStart(6, " ");
    console.log(
      `t=${sec}s  ${h.label.padEnd(12, " ")}  llr=${h.score.toFixed(3).padStart(6, " ")}  peak=${String(h.pcmPeak).padStart(5, " ")}  dur=${String(h.durFrames).padStart(2, " ")}  nb=${String(h.activeNb).padStart(2, " ")}  worst=${h.worstTokenLp.toFixed(2).padStart(5, " ")}`
    );
  }
}
const dtMs = performance.now() - t0;
const audioSec = pcm.length / 16000;
console.log(`WASM processed ${audioSec.toFixed(1)}s audio in ${dtMs.toFixed(1)}ms (${((audioSec * 1000) / dtMs).toFixed(1)}x realtime, ${(dtMs / (pcm.length / 640)).toFixed(3)} ms/40ms-frame)`);
