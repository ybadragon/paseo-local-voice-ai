// End-to-end live verification against the running http://127.0.0.1:8093 server
// using real 24kHz WAVs from benchmark-v2, plus repetition-loop & buffer-isolation checks.
import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";
import { TURN_Q, isRepetitionLoop } from "../../gate.mjs";

const DIR = path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1"));
const cases = JSON.parse(fs.readFileSync(path.join(DIR, "cases.json"), "utf8"));
const wavDir = path.join(DIR, "wavs");
const BASE = process.env.PASEO_JEV_STT_URL || "http://127.0.0.1:8093";

// 1) Unit check on repetition loop detector
assert.equal(isRepetitionLoop("Pasen. Pasen. Pasen. Pasen. Pasen. Pasen. Pasen."), true);
assert.equal(isRepetitionLoop("Hey Paseo, check my logs."), false);

// 2) Anti-poisoning check
const blob = JSON.stringify(TURN_Q).toLowerCase();
for (const c of cases) {
  for (const s of c.steps) {
    if (!s.spoken) continue;
    const norm = s.spoken.toLowerCase().replace(/[^\w\s]/g, "").trim();
    assert.ok(!blob.includes(norm), `POISONING: "${s.spoken}" found in TURN_Q`);
  }
}

// 3) Live end-to-end replay via /v1/audio/transcriptions
let ok = 0, total = 0, falseDrop = 0, falseTrig = 0, bufContam = 0;
const report = [];

for (const c of cases) {
  await fetch(`${BASE}/v1/reset`, { method: "POST" });
  // Seed prior conversation context if specified
  if (c.before?.length) {
    // Seed via decide-text? No—use cases without before for pure live HTTP, or note seeded context.
    // Wait: /v1/audio/transcriptions doesn't accept external `before`, so let's skip `before` cases
    // here or seed `user, to Paseo` / `user, to someone else` via decide-text!
    for (const line of c.before) {
      const m = line.match(/^user, to (?:Paseo|someone else): "(.*)"$/);
      if (m) {
        await fetch(`${BASE}/v1/decide-text`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ text: m[1] }),
        });
      }
    }
  }

  for (const s of c.steps) {
    total++;
    const wavBuf = fs.readFileSync(path.join(wavDir, s.wav));
    const fd = new FormData();
    fd.append("file", new Blob([wavBuf], { type: "audio/wav" }), s.wav);
    fd.append("model", "whisper-1");
    fd.append("language", "en");

    const t0 = Date.now();
    const r = await fetch(`${BASE}/v1/audio/transcriptions`, { method: "POST", body: fd });
    const j = await r.json();
    const ms = Date.now() - t0;
    const gotText = String(j.text ?? "").trim();

    const wantNonEmpty = s.want === "reply";
    const gotNonEmpty = gotText.length > 0;
    const exactOk = !s.wantSentExact || gotText === s.wantSentExact;
    const stepOk = wantNonEmpty === gotNonEmpty && exactOk;
    if (stepOk) ok++;
    if (wantNonEmpty && !gotNonEmpty) falseDrop++;
    if (!wantNonEmpty && gotNonEmpty) falseTrig++;
    if (!exactOk) bufContam++;

    report.push({ id: c.id, wav: s.wav, want: s.want, gotText, stepOk, ms });
    console.log(`${stepOk ? "OK  " : "MISS"} [${c.id}/${s.wav}] want=${s.want.padEnd(14)} (${ms}ms) text=${JSON.stringify(gotText)}`);
  }
}

await fetch(`${BASE}/v1/reset`, { method: "POST" });
console.log(`\nLIVE HTTP E2E: ${ok}/${total} (${Math.round((ok / total) * 100)}%) | falseDrop=${falseDrop} falseTrig=${falseTrig} bufContam=${bufContam}`);
fs.writeFileSync(path.join(DIR, "live-e2e-results.json"), JSON.stringify({ ok, total, falseDrop, falseTrig, bufContam, report }, null, 2));
