// Diagnostic: compare Whisper (with/without -mc 0 -sns and different prompts) vs local Parakeet
// on 24kHz WAVs (silence, faint speech, and full technical speech) matching Paseo's OpenAISTT format.
import fs from "node:fs";
import path from "node:path";
import { spawn, execFileSync } from "node:child_process";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const sherpa = require("C:/Users/brian/AppData/Local/Programs/Paseo/resources/app.asar.unpacked/node_modules/sherpa-onnx-win-x64/index.js");

function make24kWavFromFile(srcWav, gain = 1.0) {
  const buf = fs.readFileSync(srcWav);
  const srcRate = buf.readUInt32LE(24);
  const dataOff = buf.indexOf(Buffer.from("data")) + 8;
  const srcSamples = (buf.length - dataOff) / 2;
  const dstSamples = Math.round((srcSamples * 24000) / srcRate);
  const out = Buffer.alloc(44 + dstSamples * 2);
  out.write("RIFF", 0);
  out.writeUInt32LE(36 + dstSamples * 2, 4);
  out.write("WAVEfmt ", 8);
  out.writeUInt32LE(16, 16);
  out.writeUInt16LE(1, 20);
  out.writeUInt16LE(1, 22);
  out.writeUInt32LE(24000, 24);
  out.writeUInt32LE(48000, 28);
  out.writeUInt16LE(2, 32);
  out.writeUInt16LE(16, 34);
  out.write("data", 36);
  out.writeUInt32LE(dstSamples * 2, 40);
  for (let i = 0; i < dstSamples; i++) {
    const pos = (i * srcRate) / 24000;
    const i0 = Math.min(srcSamples - 1, Math.floor(pos));
    const i1 = Math.min(srcSamples - 1, i0 + 1);
    const frac = pos - i0;
    const s0 = buf.readInt16LE(dataOff + i0 * 2);
    const s1 = buf.readInt16LE(dataOff + i1 * 2);
    const val = Math.max(-32768, Math.min(32767, Math.round((s0 + (s1 - s0) * frac) * gain)));
    out.writeInt16LE(val, 44 + i * 2);
  }
  return out;
}

function makeSilenceWav(ms = 1200, noiseAmp = 25) {
  const n = Math.round((24000 * ms) / 1000);
  const out = Buffer.alloc(44 + n * 2);
  out.write("RIFF", 0);
  out.writeUInt32LE(36 + n * 2, 4);
  out.write("WAVEfmt ", 8);
  out.writeUInt32LE(16, 16);
  out.writeUInt16LE(1, 20);
  out.writeUInt16LE(1, 22);
  out.writeUInt32LE(24000, 24);
  out.writeUInt32LE(48000, 28);
  out.writeUInt16LE(2, 32);
  out.writeUInt16LE(16, 34);
  out.write("data", 36);
  out.writeUInt32LE(n * 2, 40);
  for (let i = 0; i < n; i++) {
    const v = Math.round((Math.random() * 2 - 1) * noiseAmp);
    out.writeInt16LE(v, 44 + i * 2);
  }
  return out;
}

const fixtures = [
  { name: "silence_24k", wav: makeSilenceWav(1500, 30) },
  { name: "very_quiet_paseo_24k", wav: make24kWavFromFile("C:/Users/brian/paseo-jev-stt/tuning/wavs/15a_keep_paseo.wav", 0.04) },
  { name: "normal_paseo_24k", wav: make24kWavFromFile("C:/Users/brian/paseo-jev-stt/tuning/wavs/15b_reply_paseo.wav", 1.0) },
  { name: "normal_tuning_24k", wav: make24kWavFromFile("C:/Users/brian/paseo-jev-stt/tuning/wavs/02_reply_tuning_feedback.wav", 1.0) },
];

async function testWhisper(flags, prompts) {
  const port = 8095;
  const bin = "C:/Users/brian/vision-test/whisper/Release/whisper-server.exe";
  const model = "C:/Users/brian/vision-test/models/whisper/ggml-large-v3-turbo-q8_0.bin";
  const c = spawn(bin, ["-m", model, "--host", "127.0.0.1", "--port", String(port), ...flags], {
    cwd: path.dirname(bin),
    windowsHide: true,
  });
  try {
    const deadline = Date.now() + 30_000;
    while (Date.now() < deadline) {
      try {
        const r = await fetch(`http://127.0.0.1:${port}/`);
        if (r.status < 500) break;
      } catch {}
      await new Promise((r) => setTimeout(r, 150));
    }
    for (const p of prompts) {
      console.log(`\n=== Whisper flags=[${flags.join(" ")}] prompt=${JSON.stringify(p)} ===`);
      for (const f of fixtures) {
        const fd = new FormData();
        fd.append("file", new Blob([f.wav], { type: "audio/wav" }), `${f.name}.wav`);
        fd.append("temperature", "0.0");
        fd.append("response_format", "json");
        if (p) fd.append("prompt", p);
        const t0 = Date.now();
        const r = await fetch(`http://127.0.0.1:${port}/inference`, { method: "POST", body: fd });
        const j = await r.json();
        console.log(`  ${f.name.padEnd(22)} (${Date.now() - t0}ms): ${JSON.stringify(j.text)}`);
      }
    }
  } finally {
    try { execFileSync("taskkill", ["/PID", String(c.pid), "/T", "/F"]); } catch {}
  }
}

await testWhisper(["-l", "en", "-nt", "-t", "8"], [
  "Hey Paseo. Paseo, Jev, Parakeet, Whisper, Claude, Codex, OpenCode, Antigravity.",
  "",
]);

await testWhisper(["-l", "en", "-nt", "-t", "8", "-mc", "0", "-sns", "--no-speech-thold", "0.6"], [
  "",
  "Paseo.",
]);

// Also test local Parakeet on the exact same 24kHz fixtures!
console.log("\n=== Local Parakeet v2 int8 (CPU) ===");
const modelDir = "C:/Users/brian/.paseo/models/local-speech/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8";
const rec = sherpa.createOfflineRecognizer({
  featConfig: { sampleRate: 16000, featureDim: 80 },
  modelConfig: {
    transducer: {
      encoder: path.join(modelDir, "encoder.int8.onnx"),
      decoder: path.join(modelDir, "decoder.int8.onnx"),
      joiner: path.join(modelDir, "joiner.int8.onnx"),
    },
    modelType: "nemo_transducer",
    tokens: path.join(modelDir, "tokens.txt"),
    numThreads: 4,
    debug: 0,
    provider: "cpu",
  },
});

for (const f of fixtures) {
  const n = (f.wav.length - 44) / 2;
  const samples = new Float32Array(n);
  for (let i = 0; i < n; i++) samples[i] = f.wav.readInt16LE(44 + i * 2) / 32768;
  const t0 = Date.now();
  const st = sherpa.createOfflineStream(rec);
  sherpa.acceptWaveformOffline(st, { sampleRate: 24000, samples });
  sherpa.decodeOfflineStream(rec, st);
  const res = JSON.parse(sherpa.getOfflineStreamResultAsJson(st));
  console.log(`  ${f.name.padEnd(22)} (${Date.now() - t0}ms): ${JSON.stringify(res.text)}`);
}
