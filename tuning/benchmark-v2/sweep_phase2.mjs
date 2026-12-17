// Phase 2 experiments:
// 1) Hard technical/fast/noisy 24kHz STT comparison: Whisper (-mc 0 -sns, prompt="") vs Parakeet v2 int8
// 2) Prompt v4b (attention-getter keep_listening) + confidence/probability threshold grid sweep
// 3) Buffer clearing policy comparison (keep_across_nfm vs clear_on_nfm vs clear_on_2_nfm)
import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";
import { spawn, execFileSync } from "node:child_process";
import { createRequire } from "node:module";
import { cleanTranscript } from "../../gate.mjs";

const require = createRequire(import.meta.url);
const sherpa = require("C:/Users/brian/AppData/Local/Programs/Paseo/resources/app.asar.unpacked/node_modules/sherpa-onnx-win-x64/index.js");

const DIR = path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1"));
const ROOT = path.dirname(path.dirname(DIR));
const cases = JSON.parse(fs.readFileSync(path.join(DIR, "cases.json"), "utf8"));
const sttCache = JSON.parse(fs.readFileSync(path.join(DIR, "stt-cache.json"), "utf8"));
const sweepResults = JSON.parse(fs.readFileSync(path.join(DIR, "sweep-results.json"), "utf8"));

function findJevKey() {
  if (process.env.TYPESAFE_API_KEY) return process.env.TYPESAFE_API_KEY;
  for (const f of [path.join(ROOT, ".env")]) {
    try {
      const m = fs.readFileSync(f, "utf8").match(/^TYPESAFE_API_KEY\s*=\s*"?([^"\r\n]+)"?/m);
      if (m?.[1]) return m[1].trim();
    } catch {}
  }
  throw new Error("TYPESAFE_API_KEY not found");
}
const JEV_KEY = findJevKey();

// --- 1) Hard audio STT check: fast rate + background noise + technical vocabulary ---
const hardDir = path.join(DIR, "hard-wavs");
fs.mkdirSync(hardDir, { recursive: true });
const hardPrompts = [
  { wav: "hard1_tech.wav", text: "Check why pinging the Paseo daemon on port 8093 timed out." },
  { wav: "hard2_parakeet.wav", text: "Compare Parakeet versus Whisper large v3 turbo on tsconfig and kubectl." },
  { wav: "hard3_jev.wav", text: "Hey Paseo, tune Jev thresholds without poisoning the holdout set." },
];
const psCmd = `
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.Rate = 2
$tmp = Join-Path $env:TEMP "hard_tmp.wav"
${hardPrompts.map((h) => `
$s.SetOutputToWaveFile($tmp)
$s.Speak("${h.text}")
$s.SetOutputToNull()
$buf = [System.IO.File]::ReadAllBytes($tmp)
$srcRate = [BitConverter]::ToInt32($buf, 24)
$pos = 12
while ($pos -lt $buf.Length - 8) {
  $id = [System.Text.Encoding]::ASCII.GetString($buf, $pos, 4)
  $sz = [BitConverter]::ToInt32($buf, $pos + 4)
  if ($id -eq "data") { $dataOff = $pos + 8; $dataBytes = $sz; break }
  $pos += 8 + $sz
}
$srcSamples = [int]($dataBytes / 2)
$dstSamples = [int][Math]::Round(($srcSamples * 24000.0) / $srcRate)
$out = New-Object byte[] (44 + $dstSamples * 2)
[System.Text.Encoding]::ASCII.GetBytes("RIFF").CopyTo($out, 0)
[BitConverter]::GetBytes([int](36 + $dstSamples * 2)).CopyTo($out, 4)
[System.Text.Encoding]::ASCII.GetBytes("WAVEfmt ").CopyTo($out, 8)
[BitConverter]::GetBytes([int]16).CopyTo($out, 16)
[BitConverter]::GetBytes([int16]1).CopyTo($out, 20)
[BitConverter]::GetBytes([int16]1).CopyTo($out, 22)
[BitConverter]::GetBytes([int]24000).CopyTo($out, 24)
[BitConverter]::GetBytes([int]48000).CopyTo($out, 28)
[BitConverter]::GetBytes([int16]2).CopyTo($out, 32)
[BitConverter]::GetBytes([int16]16).CopyTo($out, 34)
[System.Text.Encoding]::ASCII.GetBytes("data").CopyTo($out, 36)
[BitConverter]::GetBytes([int]($dstSamples * 2)).CopyTo($out, 40)
$rng = New-Object System.Random 7
for ($i = 0; $i -lt $dstSamples; $i++) {
  $fpos = ($i * $srcRate) / 24000.0
  $i0 = [Math]::Min($srcSamples - 1, [int][Math]::Floor($fpos))
  $s0 = [BitConverter]::ToInt16($buf, $dataOff + $i0 * 2)
  $val = $s0 + $rng.Next(-120, 121)
  if ($val -gt 32767) { $val = 32767 } elseif ($val -lt -32768) { $val = -32768 }
  [BitConverter]::GetBytes([int16]$val).CopyTo($out, 44 + $i * 2)
}
[System.IO.File]::WriteAllBytes("${path.join(hardDir, h.wav).replace(/\\/g, "\\\\")}", $out)
`).join("\n")}
$s.Dispose()
Remove-Item $tmp -ErrorAction SilentlyContinue
`;
execFileSync("powershell.exe", ["-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", psCmd]);

// Run Whisper (-mc 0 -sns, prompt="") vs Parakeet on hard WAVs
console.log("=== Hard/Fast/Noisy Technical Audio: Whisper vs Parakeet ===");
const wPort = 8097;
const wBin = "C:/Users/brian/vision-test/whisper/Release/whisper-server.exe";
const wModel = "C:/Users/brian/vision-test/models/whisper/ggml-large-v3-turbo-q8_0.bin";
const wProc = spawn(wBin, ["-m", wModel, "--host", "127.0.0.1", "--port", String(wPort), "-l", "en", "-nt", "-t", "8", "-mc", "0", "-sns", "--no-speech-thold", "0.6"], {
  cwd: path.dirname(wBin),
  windowsHide: true,
});
try {
  const deadline = Date.now() + 30_000;
  while (Date.now() < deadline) {
    try { const r = await fetch(`http://127.0.0.1:${wPort}/`); if (r.status < 500) break; } catch {}
    await new Promise((r) => setTimeout(r, 150));
  }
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
  for (const h of hardPrompts) {
    const wavBuf = fs.readFileSync(path.join(hardDir, h.wav));
    const fd = new FormData();
    fd.append("file", new Blob([wavBuf], { type: "audio/wav" }), h.wav);
    fd.append("temperature", "0.0");
    fd.append("response_format", "json");
    const wr = await (await fetch(`http://127.0.0.1:${wPort}/inference`, { method: "POST", body: fd })).json();

    const n = (wavBuf.length - 44) / 2;
    const samples = new Float32Array(n);
    for (let i = 0; i < n; i++) samples[i] = wavBuf.readInt16LE(44 + i * 2) / 32768;
    const st = sherpa.createOfflineStream(rec);
    sherpa.acceptWaveformOffline(st, { sampleRate: 24000, samples });
    sherpa.decodeOfflineStream(rec, st);
    const pr = JSON.parse(sherpa.getOfflineStreamResultAsJson(st));

    console.log(`  EXPECTED: ${h.text}`);
    console.log(`  WHISPER : ${String(wr.text).trim()}`);
    console.log(`  PARAKEET: ${String(pr.text).trim()}\n`);
  }
} finally {
  try { execFileSync("taskkill", ["/PID", String(wProc.pid), "/T", "/F"]); } catch {}
}

// --- 2) Threshold grid sweep over v4_state_explicit + clear_on_nfm ---
const v4Exp = sweepResults.find((e) => e.variantName === "v4_state_explicit" && e.sttKey === "whisper_clean_noprompt" && e.bufferPolicy === "clear_on_nfm");
console.log("=== Threshold Grid Sweep on v4_state_explicit (49 steps) ===");
function evalPolicy(rows, policyFn) {
  let ok = 0, fd = 0, ft = 0, pc = 0, oh = 0;
  for (const r of rows) {
    const d = r.probs ? policyFn({ choice: r.decided, confidence: r.conf, probabilities: r.probs }) : r.decided;
    if (d === r.want) ok++;
    if (r.want === "reply" && (d === "not_for_me" || d === "noise_ignored")) fd++;
    if ((r.want === "not_for_me" || r.want === "noise_ignored") && d === "reply") ft++;
    if (r.want === "keep_listening" && d === "reply") pc++;
    if (r.want === "reply" && d === "keep_listening") oh++;
  }
  return { ok, total: rows.length, fd, ft, pc, oh };
}

const policies = [
  { name: "argmax", fn: (t) => t.choice },
  { name: "low_reply_to_nfm(conf<0.25&nfm>=0.25)", fn: (t) => (t.choice === "reply" && t.confidence < 0.25 && (t.probabilities.not_for_me ?? 0) >= 0.25 ? "not_for_me" : t.choice) },
  { name: "low_reply_to_keep(conf<0.35&keep>=0.25)", fn: (t) => (t.choice === "reply" && t.confidence < 0.35 && (t.probabilities.keep_listening ?? 0) >= 0.25 ? "keep_listening" : t.choice) },
  { name: "low_reply_to_keep(conf<0.40&keep>=0.20)", fn: (t) => (t.choice === "reply" && t.confidence < 0.40 && (t.probabilities.keep_listening ?? 0) >= 0.20 ? "keep_listening" : t.choice) },
  { name: "strict_reply(p_reply>=0.65_else_nfm)", fn: (t) => (t.choice === "reply" && (t.probabilities.reply ?? 0) < 0.65 ? "not_for_me" : t.choice) },
  { name: "strict_reply(p_reply>=0.75_else_nfm)", fn: (t) => (t.choice === "reply" && (t.probabilities.reply ?? 0) < 0.75 ? "not_for_me" : t.choice) },
];
for (const p of policies) {
  const m = evalPolicy(v4Exp.rows, p.fn);
  console.log(`  ${p.name.padEnd(42)} -> ${m.ok}/${m.total} (${Math.round((m.ok / m.total) * 100)}%) | falseDrop=${m.fd} falseTrig=${m.ft} premCut=${m.pc} overHold=${m.oh}`);
}

// --- 3) Prompt v4b (with attention-getter keep_listening guidance) ---
const V4B_Q = {
  type: "choice",
  instructions:
    "The user has voice mode enabled on a coding and desktop assistant called Paseo. " +
    "They may also be talking to friends in the room or on Discord, or muttering at their desk. " +
    "`active_listener` tells you who the user spoke to most recently: `Paseo`, `someone_else`, or `none`. " +
    "`recent_conversation` gives the last few lines with who they were addressed to. " +
    "Rules: " +
    "1) If `active_listener` is `someone_else`, keep returning `not_for_me` unless `last_part` clearly addresses Paseo or asks Paseo to perform a coding/system action. " +
    "2) If `active_listener` is `Paseo`, follow-up remarks, answers, opinions, corrections, or suggestions about code, tests, logs, or settings are `reply` even without saying Paseo by name—unless they address another person by name, speak about Paseo in the third person to a friend, or mutter a purely physical/desk aside. " +
    "3) If `active_listener` is `none`, judge from the utterance alone: coding/system requests, questions, and feedback about the assistant are `reply`; side-chat, third-person storytelling about what Paseo did earlier, or self-narration at the desk are `not_for_me`. " +
    "4) Return `keep_listening` when `said_so_far` stops mid-phrase, announces a multi-item list whose final item has not arrived yet, only calls the assistant's name or an attention-getter (without stating the actual question or task yet), or asks to hold on while thinking.",
  criteria: {
    reply: {
      what:
        "A finished question, command, coding/system request, feedback about the assistant, or conversational follow-up meant for Paseo—including when `last_part` completes a dangling phrase or finishes the last announced item of a list in `said_so_far`",
      not_for:
        "Incomplete clauses, announced lists missing their final items, bare attention-callers with no question/task yet, talking to someone else, third-person remarks about Paseo, or personal desk muttering",
      examples: [
        "Paseo, can you hear me?",
        "Check my git status and summarize what changed.",
        "Can you turn off notification sounds in Paseo?",
        "Hold on. Okay, go ahead and run the tests.",
        "What does that error mean?",
        "That response felt too slow, let's tighten the timeout.",
        "I'm not sure changing the prompt that way is worth it.",
        "You could also try adjusting that on the next pass.",
        "Search my documents folder for. The tax PDF from last year.",
        "Check two files for me. First the readme. And second the license.",
      ],
    },
    keep_listening: {
      what:
        "The user stopped mid-clause, paused right after calling Paseo's name or an attention phrase before asking the real question, said hold on while thinking, or is partway through an announced multi-step list",
      not_for:
        "A complete request or list whose final item was just spoken (reply), or side-talk/muttering (not_for_me)",
      examples: [
        "Take a look at my recent Claude sessions in",
        "Wait, let me check which folder it's in",
        "So first I want you to",
        "Hey Paseo,",
        "Paseo, quick question.",
        "Okay assistant, hold on,",
        "I'm going to give you three things to change.",
        "I'm going to give you three things to change. First the header.",
        "I'm going to give you three things to change. First the header. Second the footer.",
      ],
    },
    not_for_me: {
      what:
        "Spoken to another person in the room or on Discord, third-person storytelling or hypotheticals about Paseo spoken to someone else, or standalone self-narration/muttering about desk/UI slips with no ask for Paseo",
      not_for:
        "Direct requests, questions, or active-chat follow-up feedback/suggestions meant for Paseo",
      examples: [
        "Ha, it got that one wrong.",
        "Jordan, you still there?",
        "Wait, let me talk to my friend on Discord for a sec.",
        "Check your headset, you're cutting out.",
        "Nice shot, man.",
        "Ugh, where did I put my coffee.",
        "Stepping away for a minute, brb.",
        "I accidentally hit caps lock again.",
        "My keyboard battery is getting low.",
        "Wait, I moved that window to the other monitor.",
        "I mentioned to Paseo yesterday to clean that folder, and it did a decent job.",
        "Watch, if I tell Paseo to run diagnostics, it will respond.",
      ],
    },
  },
};

const blob = JSON.stringify(V4B_Q).toLowerCase();
for (const c of cases) {
  for (const s of c.steps) {
    if (!s.spoken) continue;
    const norm = s.spoken.toLowerCase().replace(/[^\w\s]/g, "").trim();
    assert.ok(!blob.includes(norm), `POISONING in V4B_Q: "${s.spoken}"`);
  }
}

function inferActiveListener(recent) {
  if (!recent.length) return "none";
  const last = recent[recent.length - 1];
  if (last.startsWith("user, to Paseo:")) return "Paseo";
  if (last.startsWith("user, to someone else:")) return "someone_else";
  return "none";
}

const stt = sttCache.whisper_clean_noprompt;
const v4bRows = [];
for (const c of cases) {
  const recent = [...(c.before || [])];
  let buffered = [];
  for (const s of c.steps) {
    const cleaned = cleanTranscript(stt[s.wav].text);
    if (!cleaned) {
      v4bRows.push({ id: c.id, wav: s.wav, want: s.want, decided: "noise_ignored", ok: s.want === "noise_ignored", cleaned, sent: "" });
      continue;
    }
    const candidate = [...buffered, cleaned].join(" ");
    const r = await fetch("https://api.typesafe.ai/v1/systemone", {
      method: "POST",
      headers: { Authorization: `Bearer ${JEV_KEY}`, "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "jev-latest",
        state: {
          assistant_name: "Paseo",
          active_listener: inferActiveListener(recent),
          recent_conversation: recent.join("\n") || "(nothing yet)",
          said_so_far: candidate,
          last_part: cleaned,
        },
        questions: { turn: V4B_Q },
      }),
    });
    const j = await r.json();
    const t = j.answers?.turn;
    const decided = t?.choice || "reply";
    let sent = "";
    if (decided === "keep_listening") buffered.push(cleaned);
    else if (decided === "not_for_me") { buffered = []; recent.push(`user, to someone else: "${cleaned}"`); }
    else { sent = candidate; buffered = []; recent.push(`user, to Paseo: "${sent}"`); }
    v4bRows.push({ id: c.id, wav: s.wav, want: s.want, decided, conf: t?.confidence, probs: t?.probabilities, ok: decided === s.want && (!s.wantSentExact || sent === s.wantSentExact), cleaned, sent });
  }
}
console.log("\n=== V4B_Q + clear_on_nfm ===");
for (const p of policies.slice(0, 4)) {
  const m = evalPolicy(v4bRows, p.fn);
  console.log(`  ${p.name.padEnd(42)} -> ${m.ok}/${m.total} (${Math.round((m.ok / m.total) * 100)}%) | falseDrop=${m.fd} falseTrig=${m.ft} premCut=${m.pc} overHold=${m.oh}`);
}
for (const r of v4bRows.filter((x) => !x.ok)) {
  const ps = r.probs ? Object.entries(r.probs).map(([k, v]) => `${k}:${Math.round(v * 100)}%`).join(" ") : "";
  console.log(`  MISS [${r.id}/${r.wav}] want=${r.want} got=${r.decided} conf=${Math.round((r.conf ?? 0) * 100)}% (${ps}) | "${r.cleaned}"`);
}
fs.writeFileSync(path.join(DIR, "v4b-results.json"), JSON.stringify(v4bRows, null, 2));
