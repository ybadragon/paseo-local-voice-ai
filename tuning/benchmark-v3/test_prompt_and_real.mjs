// Test 1: Does a 1-word Whisper prompt ("Paseo.") with -mc 0 -sns --no-speech-thold 0.6
// ever echo "Paseo" on silence/clicks/noise across durations?
// Test 2: Real human utterance regression check for V6 vs V7 (ZERO misspelling regex!).
import fs from "node:fs";
import path from "node:path";
import { spawn, execFileSync } from "node:child_process";

const DIR = path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1"));
const ROOT = path.dirname(path.dirname(DIR));
const sweepData = JSON.parse(fs.readFileSync(path.join(DIR, "sweep-v3-results.json"), "utf8"));

function makeNoiseWav(ms, amp, seed) {
  const n = Math.round((24000 * ms) / 1000);
  const out = Buffer.alloc(44 + n * 2);
  out.write("RIFF", 0); out.writeUInt32LE(36 + n * 2, 4);
  out.write("WAVEfmt ", 8); out.writeUInt32LE(16, 16);
  out.writeUInt16LE(1, 20); out.writeUInt16LE(1, 22);
  out.writeUInt32LE(24000, 24); out.writeUInt32LE(48000, 28);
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

const port = 8099;
const bin = "C:/Users/brian/vision-test/whisper/Release/whisper-server.exe";
const model = "C:/Users/brian/vision-test/models/whisper/ggml-large-v3-turbo-q8_0.bin";
const proc = spawn(bin, ["-m", model, "--host", "127.0.0.1", "--port", String(port), "-l", "en", "-nt", "-t", "8", "-mc", "0", "-sns", "--no-speech-thold", "0.6"], {
  cwd: path.dirname(bin),
  windowsHide: true,
});

try {
  const deadline = Date.now() + 30_000;
  while (Date.now() < deadline) {
    try { const r = await fetch(`http://127.0.0.1:${port}/`); if (r.status < 500) break; } catch {}
    await new Promise((r) => setTimeout(r, 150));
  }

  console.log("=== Whisper 1-word prompt='Paseo.' safety test across silence/noise clips ===");
  for (const [ms, amp] of [[400, 10], [800, 30], [1200, 50], [1800, 100], [2500, 200]]) {
    const wav = makeNoiseWav(ms, amp, ms + amp);
    const fd = new FormData();
    fd.append("file", new Blob([wav], { type: "audio/wav" }), `noise_${ms}_${amp}.wav`);
    fd.append("temperature", "0.0");
    fd.append("response_format", "json");
    fd.append("prompt", "Paseo.");
    const j = await (await fetch(`http://127.0.0.1:${port}/inference`, { method: "POST", body: fd })).json();
    console.log(`  noise ${ms}ms amp=${amp} -> ${JSON.stringify(j.text.trim())}`);
  }
} finally {
  try { execFileSync("taskkill", ["/PID", String(proc.pid), "/T", "/F"]); } catch {}
}

// Now test V6 & V7 on the exact historical real human sentences from events.jsonl (no regex!)
let key = process.env.TYPESAFE_API_KEY;
if (!key) {
  for (const f of [path.join(ROOT, ".env")]) {
    try {
      const m = fs.readFileSync(f, "utf8").match(/^TYPESAFE_API_KEY\s*=\s*"?([^"\r\n]+)"?/m);
      if (m?.[1]) { key = m[1].trim(); break; }
    } catch {}
  }
}

// Reconstruct V6_Q & V7_Q by extracting from sweep_v3.mjs
const sweepSrc = fs.readFileSync(path.join(DIR, "sweep_v3.mjs"), "utf8");
const extractQ = (name) => new Function(`return ${sweepSrc.match(new RegExp(`const ${name} = (\\{[\\s\\S]*?\\n\\});`))[1]}`)();
const V6_Q = extractQ("V6_Q");
const V7_Q = new Function("V6_Q", `return ${sweepSrc.match(/const V7_Q = (\{[\s\S]*?\n\});/)[1]}`)(V6_Q);

const realCases = [
  { name: "tupaccio_after_paseo", active: "Paseo", recent: ['user, to Paseo: "I understand that background noise will still trigger you to stop your turn."'], text: "Hey, Tupaccio, check the logs.", want: "reply" },
  { name: "payco_after_paseo", active: "Paseo", recent: ['user, to Paseo: "Do you have example sentences?"'], text: "Hey, PayCO, check my Git status and summarize the recent changes.", want: "reply" },
  { name: "pacio_after_paseo", active: "Paseo", recent: ['user, to Paseo: "Check the logs."'], text: "Hey Pacio, are you listening?", want: "reply" },
  { name: "cardboard_about_paseo", active: "someone_else", recent: ['user, to someone else: "You have never had a radish?"'], text: "This entire time I've been talking to you Cardboard, it hasn't been picked up by Paseo.", want: "not_for_me" },
  { name: "buffer_feedback", active: "Paseo", lastAssistant: "One tiny thing I noticed: so if you'd like, I can also clear any leftover buffer.", recent: ['user, to Paseo: "Hey, Paseo, look into the logs."'], text: "I don't know if it makes sense to clear the leftover buffer or not.", want: "reply" },
  { name: "fine_tuning_suggestion", active: "Paseo", lastAssistant: "One tiny thing I noticed: so if you'd like, I can also clear any leftover buffer.", recent: ['user, to Paseo: "I don\'t know if it makes sense to clear the leftover buffer or not."'], text: "Things you can try when you're doing more fine tuning.", want: "reply" },
  { name: "no_name_pushback", active: "Paseo", lastAssistant: "I'll add both of those spellings to the name normalizer right now.", recent: ['user, to Paseo: "Check the logs."'], text: "Adding additional spellings into gate.mjs isn't going to scale long term.", want: "reply" },
  { name: "paseo_in_third_person", active: "someone_else", recent: ['user, to someone else: "Cool. Oh, look at that cardboard."'], text: "But if I ask Paesio to look into the logs, it might pick it up.", want: "not_for_me" },
];

for (const [qname, q] of [["V6_Q", V6_Q], ["V7_Q", V7_Q]]) {
  console.log(`\n=== Real historical human utterances (${qname}, ZERO regex) ===`);
  let pass = 0;
  for (const rc of realCases) {
    const r = await fetch("https://api.typesafe.ai/v1/systemone", {
      method: "POST",
      headers: { Authorization: `Bearer ${key}`, "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "jev-latest",
        state: {
          assistant_name: "Paseo",
          active_listener: rc.active,
          ...(rc.lastAssistant ? { last_assistant_reply: rc.lastAssistant } : {}),
          recent_conversation: rc.recent.join("\n"),
          said_so_far: rc.text,
          last_part: rc.text,
        },
        questions: { turn: q },
      }),
    });
    const j = await r.json();
    const t = j.answers?.turn;
    let decided = t?.choice || "reply";
    const p = t?.probabilities || {};
    if (rc.active === "someone_else" && decided === "reply" && t?.confidence < 0.40 && (p.not_for_me ?? 0) >= 0.40) decided = "not_for_me";
    else if (decided === "reply" && t?.confidence < 0.30 && (p.not_for_me ?? 0) >= 0.40) decided = "not_for_me";
    else if (decided === "reply" && t?.confidence < 0.35 && (p.keep_listening ?? 0) >= 0.25) decided = "keep_listening";
    const ok = decided === rc.want;
    if (ok) pass++;
    const ps = Object.entries(p).map(([k, v]) => `${k}:${Math.round(v * 100)}%`).join(" ");
    console.log(`  ${ok ? "OK  " : "MISS"} [${rc.name.padEnd(24)}] want=${rc.want.padEnd(10)} got=${decided.padEnd(10)} (${Math.round((t?.confidence ?? 0) * 100)}% ${ps})`);
  }
  console.log(`  Score: ${pass}/${realCases.length}`);
}
