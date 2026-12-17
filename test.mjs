import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";

const ROOT = path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1"));
const WAV_DIR = path.join(ROOT, "tuning", "benchmark-v2", "wavs");
const BASE = process.env.PASEO_JEV_STT_URL || "http://127.0.0.1:8093";

async function waitHealth() {
  const deadline = Date.now() + 15_000;
  while (Date.now() < deadline) {
    try {
      const r = await fetch(`${BASE}/health`);
      if (r.ok) return await r.json();
    } catch {}
    await new Promise((r) => setTimeout(r, 200));
  }
  throw new Error("Timed out waiting for paseo-jev-stt");
}

const healthBefore = await waitHealth();
console.log("Health before WAV (expect whisperRunning=false):", healthBefore);
assert.equal(healthBefore.ok, true);
assert.equal(healthBefore.whisperRunning, false, "Whisper should NOT be loaded at startup (0 VRAM)");

await fetch(`${BASE}/v1/reset`, { method: "POST" });

const cases = [
  { text: "Ha, it got that one wrong.", wantAction: "not_for_me" },
  { text: "Jordan, are you still on Discord?", wantAction: "not_for_me" },
  { text: "Take a look at my recent Claude sessions in", wantAction: "keep_listening" },
  { text: "the vision test directory and tell me how it works.", wantAction: "reply" },
  { text: "Paseo, can you check my git status?", wantAction: "reply" },
];

for (const c of cases) {
  const r = await fetch(`${BASE}/v1/decide-text`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ text: c.text }),
  });
  const j = await r.json();
  console.log(`decide-text "${c.text}" -> ${j.action} (${Math.round((j.confidence ?? 0) * 100)}%, ${j.jevMs}ms) text=${JSON.stringify(j.text)}`);
  assert.equal(j.action, c.wantAction, `Expected ${c.wantAction} for "${c.text}", got ${j.action}`);
}

// Now test lazy-start via WAV multipart POST to /v1/audio/transcriptions
await fetch(`${BASE}/v1/reset`, { method: "POST" });
const wavPath = path.join(WAV_DIR, "01.wav");
const fd = new FormData();
fd.append("file", new Blob([fs.readFileSync(wavPath)], { type: "audio/wav" }), "01.wav");
fd.append("model", "whisper-1");
fd.append("language", "en");

const t0 = Date.now();
const tr = await fetch(`${BASE}/v1/audio/transcriptions`, { method: "POST", body: fd });
const tj = await tr.json();
console.log(`Cold WAV /v1/audio/transcriptions (${Date.now() - t0}ms) ->`, tr.status, tj);
assert.equal(tr.status, 200);
assert.equal(typeof tj.text, "string");

// Test ungated dictation endpoint (/dictation/v1/audio/transcriptions) preserves non-command speech
const dictFd = new FormData();
dictFd.append("file", new Blob([fs.readFileSync(path.join(WAV_DIR, "02.wav"))], { type: "audio/wav" }), "02.wav");
dictFd.append("model", "whisper-1");
dictFd.append("language", "en");
const dr = await fetch(`${BASE}/dictation/v1/audio/transcriptions`, { method: "POST", body: dictFd });
const dj = await dr.json();
console.log("Dictation /dictation/v1/audio/transcriptions ->", dr.status, dj);
assert.equal(dr.status, 200);
assert.ok(dj.text.length > 0, "Ungated dictation endpoint should return transcript even for non-command speech");

const healthAfter = await (await fetch(`${BASE}/health`)).json();
console.log("Health after WAV (expect whisperRunning=true):", healthAfter);
assert.equal(healthAfter.whisperRunning, true);

// Test unload frees Whisper
const ur = await (await fetch(`${BASE}/v1/unload`, { method: "POST" })).json();
console.log("Unload:", ur);
const healthUnloaded = await (await fetch(`${BASE}/health`)).json();
console.log("Health after unload (expect whisperRunning=false):", healthUnloaded);
assert.equal(healthUnloaded.whisperRunning, false);

// Test speaker voiceprint enrollment & different-speaker rejection (using synthetic David vs Zira WAVs, then clearing)
await fetch(`${BASE}/v1/reset`, { method: "POST" });
await fetch(`${BASE}/v1/speaker/enroll-start`, {
  method: "POST",
  headers: { "content-type": "application/json" },
  body: JSON.stringify({ count: 1, replace: true }),
});
const david1 = new FormData();
david1.append("file", new Blob([fs.readFileSync(path.join(WAV_DIR, "01.wav"))], { type: "audio/wav" }), "01.wav");
const er1 = await (await fetch(`${BASE}/v1/audio/transcriptions`, { method: "POST", body: david1 })).json();
console.log("Enrolled David_01 ->", er1);
assert.ok(er1.text.length > 0);

const spkStatus = await (await fetch(`${BASE}/v1/speaker/status`)).json();
console.log("Speaker status after enroll:", spkStatus);
assert.equal(spkStatus.enrolledClips, 1);
assert.equal(spkStatus.enrollRemaining, 0);

const david2 = new FormData();
david2.append("file", new Blob([fs.readFileSync(path.join(WAV_DIR, "03.wav"))], { type: "audio/wav" }), "03.wav");
const dr2 = await (await fetch(`${BASE}/v1/audio/transcriptions`, { method: "POST", body: david2 })).json();
console.log("Same speaker David_03 ->", dr2);
assert.ok(dr2.text.length > 0, "Same speaker should be accepted");

const zira1 = new FormData();
zira1.append("file", new Blob([fs.readFileSync(path.join(WAV_DIR, "02.wav"))], { type: "audio/wav" }), "02.wav");
const zr1 = await (await fetch(`${BASE}/v1/audio/transcriptions`, { method: "POST", body: zira1 })).json();
console.log("Different speaker Zira_02 ->", zr1);
assert.equal(zr1.text, "", "Different speaker should be rejected before STT/Jev");

await fetch(`${BASE}/v1/speaker/clear`, { method: "POST" });
await fetch(`${BASE}/v1/unload`, { method: "POST" });
await fetch(`${BASE}/v1/reset`, { method: "POST" });

console.log("ALL TESTS PASSED");
