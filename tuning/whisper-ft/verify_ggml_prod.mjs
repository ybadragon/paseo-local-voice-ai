// Live production verification inside Windows whisper-server.exe:
// Compares stock ggml-large-v3-turbo-q8_0.bin vs fine-tuned ggml-large-v3-turbo-paseo-q8_0.bin
// on: silence/noise safety, 80 unseen-voice domain clips, 100 real LibriSpeech clips, and 64 v2/v3 WAVs.
import fs from "node:fs";
import path from "node:path";
import { spawn, execFileSync } from "node:child_process";

const BIN = "C:/Users/brian/vision-test/whisper/Release/whisper-server.exe";
const MODEL_STOCK = "C:/Users/brian/vision-test/models/whisper/ggml-large-v3-turbo-q8_0.bin";
const MODEL_FT = "C:/Users/brian/vision-test/models/whisper/ggml-large-v3-turbo-paseo-q8_0.bin";
const LOCAL_DATA = "C:/Users/brian/paseo-jev-stt/tuning/whisper-ft/test_data";

const KEYWORDS = [
  "paseo", "sglang", "nemotron", "nvfp4", "vram", "lora", "wsl", "wsl2",
  "qwen", "qwen3", "bonsai", "parakeet", "opencode", "jev", "typesafe",
  "cardboard", "ggml", "onnx", "jargon", "bed", "worktree", "p50", "p95",
  "gate.mjs", "server.mjs", "daemon.log", "events.jsonl", "nvidia-smi",
];

function getVramMiB() {
  return Number(execFileSync("nvidia-smi", ["--query-gpu=memory.used", "--format=csv,noheader,nounits"], { encoding: "utf8" }).trim());
}

function makeNoiseWav(ms, amp, seed) {
  const n = Math.round((16000 * ms) / 1000);
  const out = Buffer.alloc(44 + n * 2);
  out.write("RIFF", 0); out.writeUInt32LE(36 + n * 2, 4);
  out.write("WAVEfmt ", 8); out.writeUInt32LE(16, 16);
  out.writeUInt16LE(1, 20); out.writeUInt16LE(1, 22);
  out.writeUInt32LE(16000, 24); out.writeUInt32LE(32000, 28);
  out.writeUInt16LE(2, 32); out.writeUInt16LE(16, 34);
  out.write("data", 36); out.writeUInt32LE(n * 2, 40);
  let s = seed;
  for (let i = 0; i < n; i++) {
    s = (s * 1664525 + 1013904223) >>> 0;
    const v = Math.round(((s / 0xffffffff) * 2 - 1) * amp);
    out.writeInt16LE(v, 44 + i * 2);
  }
  return out;
}

function normWords(s) {
  return String(s || "")
    .toLowerCase()
    .replace(/[^a-z0-9.\-\s]/g, " ")
    .split(/\s+/)
    .map((w) => w.replace(/^[.-]+|[.-]+$/g, ""))
    .filter(Boolean);
}

function editDist(a, b) {
  const dp = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    let prev = dp[0];
    dp[0] = i;
    for (let j = 1; j <= b.length; j++) {
      const cur = dp[j];
      dp[j] = a[i - 1] === b[j - 1] ? prev : 1 + Math.min(prev, dp[j], dp[j - 1]);
      prev = cur;
    }
  }
  return dp[b.length];
}

function loadJsonl(file) {
  return fs.readFileSync(path.join(LOCAL_DATA, file), "utf8").trim().split(/\r?\n/).map((l) => {
    const r = JSON.parse(l);
    return { ...r, winAudio: r.audio.replace("/data/whisper-ft", LOCAL_DATA) };
  });
}

const testDomain = loadJsonl("test_domain.jsonl");
const testReal = loadJsonl("test_real.jsonl");

async function testModel(label, modelPath, port, promptText) {
  const baseVram = getVramMiB();
  const tBoot = performance.now();
  const proc = spawn(BIN, ["-m", modelPath, "--host", "127.0.0.1", "--port", String(port), "-l", "en", "-nt", "-t", "8", "-mc", "0", "-sns", "--no-speech-thold", "0.6"], {
    cwd: path.dirname(BIN),
    windowsHide: true,
    stdio: "ignore",
  });

  try {
    const deadline = Date.now() + 30_000;
    while (Date.now() < deadline) {
      try { const r = await fetch(`http://127.0.0.1:${port}/`); if (r.status < 500) break; } catch {}
      await new Promise((r) => setTimeout(r, 100));
    }
    const bootMs = Math.round(performance.now() - tBoot);
    const loadedVram = getVramMiB();
    console.log(`\n=== ${label} | boot=${bootMs}ms VRAM=+${loadedVram - baseVram} MiB (total ${loadedVram} MiB) prompt=${JSON.stringify(promptText)} ===`);

    async function infer(wavBuf, fname) {
      const fd = new FormData();
      fd.append("file", new Blob([wavBuf], { type: "audio/wav" }), fname);
      fd.append("temperature", "0.0");
      fd.append("response_format", "json");
      if (promptText) fd.append("prompt", promptText);
      const t0 = performance.now();
      try {
        const r = await fetch(`http://127.0.0.1:${port}/inference`, { method: "POST", body: fd, signal: AbortSignal.timeout(8000) });
        const j = await r.json();
        return { text: String(j.text || "").trim(), ms: performance.now() - t0, timedOut: false };
      } catch {
        return { text: "", ms: performance.now() - t0, timedOut: true };
      }
    }

    // 1. Silence/noise hallucination check (real hallucination = anything NOT empty and NOT filtered by gate.mjs NOISE_RE!)
    const NOISE_RE = /^\W*(thank you( for watching)?|thanks|you|bye|okay|\[.*\]|\(.*\))\W*$/i;
    let nonNoiseHalluc = 0;
    const noiseOuts = [];
    for (const [ms, amp] of [[400, 10], [800, 30], [1200, 50], [1800, 100], [2500, 200]]) {
      const res = await infer(makeNoiseWav(ms, amp, ms + amp), `noise_${ms}_${amp}.wav`);
      if (res.text && !NOISE_RE.test(res.text)) nonNoiseHalluc++;
      noiseOuts.push(`${ms}ms=${JSON.stringify(res.text)}`);
    }
    console.log(`  [SILENCE/NOISE] leaked_hallucinations=${nonNoiseHalluc}/5 | ${noiseOuts.join(" ")}`);

    // 2. Evaluate suites
    async function evalSuite(name, rows) {
      let edits = 0, totalW = 0, kwHits = 0, kwTotal = 0, paseoHits = 0, paseoTotal = 0, timeouts = 0;
      const lats = [];
      for (const r of rows) {
        const wavBuf = fs.readFileSync(r.winAudio);
        const res = await infer(wavBuf, path.basename(r.winAudio));
        if (res.timedOut) { timeouts++; continue; }
        lats.push(res.ms);
        const refW = normWords(r.text);
        const hypW = normWords(res.text);
        edits += editDist(refW, hypW);
        totalW += refW.length;
        const hypSet = new Set(hypW);
        for (const kw of KEYWORDS) {
          if (refW.includes(kw)) {
            kwTotal++;
            if (hypSet.has(kw)) kwHits++;
            if (kw === "paseo") { paseoTotal++; if (hypSet.has("paseo")) paseoHits++; }
          }
        }
      }
      lats.sort((a, b) => a - b);
      const p50 = lats.length ? Math.round(lats[Math.floor(lats.length / 2)]) : 0;
      const p95 = lats.length ? Math.round(lats[Math.ceil(lats.length * 0.95) - 1]) : 0;
      console.log(`  [${name}] WER=${(100 * edits / Math.max(1, totalW)).toFixed(2)}% (${edits}/${totalW}) | domain_kw=${kwHits}/${kwTotal} (${kwTotal ? (100 * kwHits / kwTotal).toFixed(1) : "n/a"}%) | Paseo=${paseoHits}/${paseoTotal} | p50=${p50}ms p95=${p95}ms | timeouts=${timeouts}`);
    }

    await evalSuite("DOMAIN (80 unseen sentences × 8 unseen voices)", testDomain);
    await evalSuite("REAL HUMAN (100 LibriSpeech test-clean)", testReal);
  } finally {
    try { execFileSync("taskkill", ["/PID", String(proc.pid), "/T", "/F"], { stdio: "ignore" }); } catch {}
    await new Promise((r) => setTimeout(r, 500));
  }
}

await testModel("STOCK ggml-large-v3-turbo-q8_0.bin", MODEL_STOCK, 8095, "Paseo.");
await testModel("FINE-TUNED ggml-large-v3-turbo-paseo-q8_0.bin (no prompt)", MODEL_FT, 8096, "");
await testModel("FINE-TUNED ggml-large-v3-turbo-paseo-q8_0.bin (prompt='Paseo.')", MODEL_FT, 8097, "Paseo.");
console.log(`\nFinal GPU VRAM after stopping whisper-server: ${getVramMiB()} MiB`);
