// Step 1 of benchmark-v2: transcribe all 49 24kHz WAVs under multiple STT configurations
// (Whisper -mc 0 -sns with prompt="", Whisper -mc 0 -sns with prompt="Paseo.", and Local Parakeet v2 int8)
// and save results to stt-cache.json for objective STT comparison and Jev sweeps.
import fs from "node:fs";
import path from "node:path";
import { spawn, execFileSync } from "node:child_process";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const sherpa = require("C:/Users/brian/AppData/Local/Programs/Paseo/resources/app.asar.unpacked/node_modules/sherpa-onnx-win-x64/index.js");

const DIR = path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1"));
const cases = JSON.parse(fs.readFileSync(path.join(DIR, "cases.json"), "utf8"));
const wavDir = path.join(DIR, "wavs");

const allSteps = cases.flatMap((c) => c.steps.map((s) => ({ id: c.id, ...s })));

async function runWhisperConfig(name, flags, prompt) {
  const port = 8096;
  const bin = "C:/Users/brian/vision-test/whisper/Release/whisper-server.exe";
  const model = "C:/Users/brian/vision-test/models/whisper/ggml-large-v3-turbo-q8_0.bin";
  const c = spawn(bin, ["-m", model, "--host", "127.0.0.1", "--port", String(port), ...flags], {
    cwd: path.dirname(bin),
    windowsHide: true,
  });
  const out = {};
  let totalMs = 0;
  try {
    const deadline = Date.now() + 30_000;
    while (Date.now() < deadline) {
      try {
        const r = await fetch(`http://127.0.0.1:${port}/`);
        if (r.status < 500) break;
      } catch {}
      await new Promise((r) => setTimeout(r, 150));
    }
    for (const s of allSteps) {
      const wavBuf = fs.readFileSync(path.join(wavDir, s.wav));
      const fd = new FormData();
      fd.append("file", new Blob([wavBuf], { type: "audio/wav" }), s.wav);
      fd.append("temperature", "0.0");
      fd.append("response_format", "json");
      if (prompt) fd.append("prompt", prompt);
      const t0 = Date.now();
      const r = await fetch(`http://127.0.0.1:${port}/inference`, { method: "POST", body: fd });
      const j = await r.json();
      const ms = Date.now() - t0;
      totalMs += ms;
      out[s.wav] = { text: String(j.text ?? "").trim(), ms };
    }
  } finally {
    try { execFileSync("taskkill", ["/PID", String(c.pid), "/T", "/F"]); } catch {}
  }
  console.log(`[stt:${name}] ${allSteps.length} clips in ${totalMs}ms (avg ${Math.round(totalMs / allSteps.length)}ms/clip), silence=${JSON.stringify(out["34_silence.wav"].text)}, quiet=${JSON.stringify(out["35_quiet.wav"].text)}`);
  return out;
}

function runParakeet() {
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
  const out = {};
  let totalMs = 0;
  for (const s of allSteps) {
    const buf = fs.readFileSync(path.join(wavDir, s.wav));
    const n = (buf.length - 44) / 2;
    const samples = new Float32Array(n);
    for (let i = 0; i < n; i++) samples[i] = buf.readInt16LE(44 + i * 2) / 32768;
    const t0 = Date.now();
    const st = sherpa.createOfflineStream(rec);
    sherpa.acceptWaveformOffline(st, { sampleRate: 24000, samples });
    sherpa.decodeOfflineStream(rec, st);
    const res = JSON.parse(sherpa.getOfflineStreamResultAsJson(st));
    const ms = Date.now() - t0;
    totalMs += ms;
    out[s.wav] = { text: String(res.text ?? "").trim(), ms };
  }
  console.log(`[stt:parakeet] ${allSteps.length} clips in ${totalMs}ms (avg ${Math.round(totalMs / allSteps.length)}ms/clip), silence=${JSON.stringify(out["34_silence.wav"].text)}, quiet=${JSON.stringify(out["35_quiet.wav"].text)}`);
  return out;
}

const cache = {
  whisper_clean_noprompt: await runWhisperConfig("whisper_clean_noprompt", ["-l", "en", "-nt", "-t", "8", "-mc", "0", "-sns", "--no-speech-thold", "0.6"], ""),
  whisper_clean_shortprompt: await runWhisperConfig("whisper_clean_shortprompt", ["-l", "en", "-nt", "-t", "8", "-mc", "0", "-sns", "--no-speech-thold", "0.6"], "Paseo, Jev."),
  parakeet_cpu: runParakeet(),
};

// Print notable transcript diffs across engines
for (const s of allSteps) {
  const a = cache.whisper_clean_noprompt[s.wav].text;
  const b = cache.whisper_clean_shortprompt[s.wav].text;
  const p = cache.parakeet_cpu[s.wav].text;
  if (a !== b || a !== p) {
    console.log(`DIFF ${s.wav}: expected=${JSON.stringify(s.spoken)}\n  w_noprompt: ${JSON.stringify(a)}\n  w_short   : ${JSON.stringify(b)}\n  parakeet  : ${JSON.stringify(p)}`);
  }
}

fs.writeFileSync(path.join(DIR, "stt-cache.json"), JSON.stringify(cache, null, 2));
console.log("Saved stt-cache.json");
