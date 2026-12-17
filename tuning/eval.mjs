// Held-out WAV + Jev evaluation script.
// Reads each WAV in tuning/wavs, transcribes with whisper-server.exe, runs Jev TURN_Q,
// and saves full transcripts, probabilities, and accuracy to tuning/results-<tag>.json.
import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";

const TUNING_DIR = path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1"));
const ROOT = path.dirname(TUNING_DIR);
const TAG = process.argv[2] || "baseline";

function findJevKey() {
  if (process.env.TYPESAFE_API_KEY) return process.env.TYPESAFE_API_KEY;
  for (const file of [
    path.join(ROOT, ".env"),
  ]) {
    try {
      const m = fs.readFileSync(file, "utf8").match(/^TYPESAFE_API_KEY\s*=\s*"?([^"\r\n]+)"?/m);
      if (m?.[1]) return m[1].trim();
    } catch {}
  }
  throw new Error("TYPESAFE_API_KEY not found");
}

// Load TURN_Q (and optional gate helper) from server.mjs or gate.mjs
const gatePath = path.join(ROOT, "gate.mjs");
let TURN_Q, cleanTranscript, applyDecisionRule, inferActiveListener, WHISPER_PROMPT;
if (fs.existsSync(gatePath)) {
  const gate = await import(`file:///${gatePath.replace(/\\/g, "/")}?t=${Date.now()}`);
  TURN_Q = gate.TURN_Q;
  cleanTranscript = gate.cleanTranscript;
  applyDecisionRule = gate.applyDecisionRule;
  inferActiveListener = gate.inferActiveListener;
  WHISPER_PROMPT = gate.WHISPER_PROMPT;
} else {
  const src = fs.readFileSync(path.join(ROOT, "server.mjs"), "utf8");
  const m = src.match(/const TURN_Q = (\{[\s\S]*?\n\});/);
  if (!m) throw new Error("Could not extract TURN_Q from server.mjs");
  const ASSISTANT_NAME = "Paseo";
  TURN_Q = new Function("ASSISTANT_NAME", `return ${m[1]}`)(ASSISTANT_NAME);
  cleanTranscript = (t) => t.trim();
  applyDecisionRule = (turn) => turn?.choice || "reply";
  inferActiveListener = () => "none";
  WHISPER_PROMPT = "";
}

const cases = JSON.parse(fs.readFileSync(path.join(TUNING_DIR, "cases.json"), "utf8"));

// Anti-poisoning check: verify none of the held-out utterances appear inside TURN_Q criteria/examples.
const promptBlob = JSON.stringify(TURN_Q).toLowerCase();
for (const c of cases) {
  for (const s of c.steps) {
    const norm = s.spoken.toLowerCase().replace(/[^\w\s]/g, "").trim();
    assert.ok(!promptBlob.includes(norm), `TEST POISONING DETECTED: "${s.spoken}" found in TURN_Q!`);
  }
}
console.log("[check] Anti-poisoning check passed: 0 held-out utterances appear in TURN_Q.");

// Ensure whisper-server is awake (if not running, poke /v1/audio/transcriptions or error cleanly)
async function ensureWhisperUp() {
  try {
    const r = await fetch("http://127.0.0.1:8092/");
    if (r.status < 500) return;
  } catch {}
  // Trigger lazy-start via server.mjs health/WAV if needed
  const firstWav = path.join(TUNING_DIR, "wavs", cases[0].steps[0].wav);
  const fd = new FormData();
  fd.append("file", new Blob([fs.readFileSync(firstWav)], { type: "audio/wav" }), cases[0].steps[0].wav);
  await fetch("http://127.0.0.1:8093/v1/audio/transcriptions", { method: "POST", body: fd });
}

await ensureWhisperUp();

async function transcribeWav(wavFile) {
  const wavPath = path.join(TUNING_DIR, "wavs", wavFile);
  const fd = new FormData();
  fd.append("file", new Blob([fs.readFileSync(wavPath)], { type: "audio/wav" }), wavFile);
  fd.append("temperature", "0.0");
  fd.append("response_format", "json");
  fd.append("language", "en");
  fd.append("prompt", WHISPER_PROMPT);
  const t0 = Date.now();
  const r = await fetch("http://127.0.0.1:8092/inference", { method: "POST", body: fd });
  const j = await r.json();
  return { rawText: String(j.text ?? "").trim(), ms: Date.now() - t0 };
}

const key = findJevKey();
async function callJev(state) {
  const t0 = Date.now();
  const r = await fetch("https://api.typesafe.ai/v1/systemone", {
    method: "POST",
    headers: { Authorization: `Bearer ${key}`, "Content-Type": "application/json" },
    body: JSON.stringify({ model: "jev-latest", state, questions: { turn: TURN_Q } }),
  });
  const j = await r.json();
  return { turn: j.answers?.turn, ms: Date.now() - t0 };
}

const results = [];
let passed = 0;
let total = 0;

for (const c of cases) {
  const recent = [...(c.before || [])];
  const buffered = [];
  for (const s of c.steps) {
    total++;
    const w = await transcribeWav(s.wav);
    const cleaned = cleanTranscript(w.rawText);
    const candidate = [...buffered, cleaned].join(" ");
    const state = {
      assistant_name: "Paseo",
      active_listener: inferActiveListener(recent, "Paseo"),
      recent_conversation: recent.join("\n") || "(nothing yet)",
      said_so_far: candidate,
      last_part: cleaned,
    };
    const jr = await callJev(state);
    const decided = applyDecisionRule(jr.turn, { activeListener: state.active_listener });
    const ok = decided === s.want;
    if (ok) passed++;

    if (decided === "keep_listening") {
      buffered.push(cleaned);
    } else if (decided === "not_for_me") {
      recent.push(`user, to someone else: "${cleaned}"`);
    } else {
      buffered.length = 0;
      recent.push(`user, to Paseo: "${candidate}"`);
    }

    const row = {
      id: c.id,
      category: c.category,
      wav: s.wav,
      spoken: s.spoken,
      whisperRaw: w.rawText,
      cleaned,
      want: s.want,
      jevChoice: jr.turn?.choice,
      jevConf: jr.turn?.confidence,
      jevProbs: jr.turn?.probabilities,
      decided,
      ok,
      whisperMs: w.ms,
      jevMs: jr.ms,
    };
    results.push(row);
    const probsStr = jr.turn?.probabilities
      ? Object.entries(jr.turn.probabilities).map(([k, v]) => `${k}:${Math.round(v * 100)}%`).join(" ")
      : "";
    console.log(
      `${ok ? "OK  " : "MISS"} [${c.id}] want=${s.want.padEnd(14)} got=${decided.padEnd(14)} raw=${String(jr.turn?.choice).padEnd(14)} conf=${Math.round((jr.turn?.confidence ?? 0) * 100)}% (${probsStr}) | "${cleaned}"`,
    );
  }
}

const summary = { tag: TAG, passed, total, accuracy: Number((passed / total).toFixed(4)), timestamp: new Date().toISOString(), turnQ: TURN_Q, results };
const outPath = path.join(TUNING_DIR, `results-${TAG}.json`);
fs.writeFileSync(outPath, JSON.stringify(summary, null, 2));
console.log(`\nSummary (${TAG}): ${passed}/${total} (${Math.round((passed / total) * 100)}%) saved to ${outPath}`);
