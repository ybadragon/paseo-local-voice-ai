// Benchmark-v3 + Benchmark-v2 combined sweep (65 held-out WAV steps, ZERO misspelling regex!)
// Compares current V4_Q (no regex) vs intent+context prompt architectures v6 and v7.
import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";
import { spawn, execFileSync } from "node:child_process";
import { TURN_Q as V4_Q, NOISE_RE, isRepetitionLoop, inferActiveListener, applyDecisionRule } from "../../gate.mjs";

const DIR = path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1"));
const TUNING_DIR = path.dirname(DIR);
const ROOT = path.dirname(TUNING_DIR);

const casesV3 = JSON.parse(fs.readFileSync(path.join(DIR, "cases.json"), "utf8").replace(/^\uFEFF/, ""));
const casesV2 = JSON.parse(fs.readFileSync(path.join(TUNING_DIR, "benchmark-v2", "cases.json"), "utf8"));
const sttV2 = JSON.parse(fs.readFileSync(path.join(TUNING_DIR, "benchmark-v2", "stt-cache.json"), "utf8")).whisper_clean_noprompt;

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

// Clean WITHOUT any assistant-name misspelling regex!
function cleanNoRegex(raw) {
  if (isRepetitionLoop(raw)) return "";
  const lines = String(raw || "")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  while (lines.length && NOISE_RE.test(lines[0])) lines.shift();
  while (lines.length && NOISE_RE.test(lines[lines.length - 1])) lines.pop();
  return lines.join(" ").trim();
}

// Transcribe benchmark-v3 WAVs once with clean Whisper (-mc 0 -sns, prompt="")
const v3CachePath = path.join(DIR, "stt-cache-v3.json");
let sttV3;
if (fs.existsSync(v3CachePath)) {
  sttV3 = JSON.parse(fs.readFileSync(v3CachePath, "utf8"));
} else {
  const port = 8098;
  const bin = "C:/Users/brian/vision-test/whisper/Release/whisper-server.exe";
  const model = "C:/Users/brian/vision-test/models/whisper/ggml-large-v3-turbo-q8_0.bin";
  const c = spawn(bin, ["-m", model, "--host", "127.0.0.1", "--port", String(port), "-l", "en", "-nt", "-t", "8", "-mc", "0", "-sns", "--no-speech-thold", "0.6"], {
    cwd: path.dirname(bin),
    windowsHide: true,
  });
  sttV3 = {};
  try {
    const deadline = Date.now() + 30_000;
    while (Date.now() < deadline) {
      try { const r = await fetch(`http://127.0.0.1:${port}/`); if (r.status < 500) break; } catch {}
      await new Promise((r) => setTimeout(r, 150));
    }
    for (const cs of casesV3) {
      for (const s of cs.steps) {
        const wavBuf = fs.readFileSync(path.join(DIR, "wavs", s.wav));
        const fd = new FormData();
        fd.append("file", new Blob([wavBuf], { type: "audio/wav" }), s.wav);
        fd.append("temperature", "0.0");
        fd.append("response_format", "json");
        const r = await fetch(`http://127.0.0.1:${port}/inference`, { method: "POST", body: fd });
        const j = await r.json();
        sttV3[s.wav] = { text: String(j.text ?? "").trim() };
      }
    }
  } finally {
    try { execFileSync("taskkill", ["/PID", String(c.pid), "/T", "/F"]); } catch {}
  }
  fs.writeFileSync(v3CachePath, JSON.stringify(sttV3, null, 2));
}
console.log("[stt] benchmark-v3 transcripts ready:", Object.keys(sttV3).length);

// --- Prompt Variant V6: Intent + Context first (no brittle unknown-name rejection!) ---
const V6_Q = {
  type: "choice",
  instructions:
    "The user has voice mode enabled on a coding and desktop assistant called Paseo. " +
    "They may also talk to friends on Discord or family in the room, or mutter at their desk. " +
    "IMPORTANT about speech-to-text: STT often misspells or garbles 'Paseo' into strange/unfamiliar words at the start of a request, OR the user omits the assistant's name completely. NEVER reject a request just because an opening word looks unfamiliar or misspelled. " +
    "Judge from INTENT and CONTEXT (`active_listener`, `last_assistant_reply`, `recent_conversation`, `said_so_far`, `last_part`): " +
    "1) INTENT TO ASSISTANT (`reply`): Asking to inspect, check, explain, run, restart, debug, edit, read, or summarize code, logs, servers, ports, configs, models, or files—OR replying directly to `last_assistant_reply` (answering a question Paseo asked, agreeing/disagreeing, giving architectural feedback)—is `reply` EVEN with a garbled name or no name, and EVEN if `active_listener` was `someone_else`. " +
    "2) TALKING TO A PERSON / ABOUT ASSISTANT (`not_for_me`): Casual chat with friends/family (food, gaming, dinner, personal questions), asking a teammate what *they* did (e.g. 'Hey Marcus, did you...'), telling a friend in the third person what the assistant did or didn't pick up ('it hasn't been picked up', 'nothing got sent to Paseo', 'asking the AI right now'), or self-narration/muttering about desk/UI slips with no coding/assistant ask. " +
    "3) Sticky side-chat: When `active_listener` is `someone_else`, ambiguous conversational remarks without coding/assistant intent stay `not_for_me`; when `active_listener` is `Paseo`, conversational opinions/follow-ups about the current work are `reply`. " +
    "4) `keep_listening`: Mid-clause stops, unfinished announced lists, or hold-on thinking pauses.",
  criteria: {
    reply: {
      what:
        "A finished coding/desktop/assistant request, question, feedback, or reply to `last_assistant_reply`—regardless of whether Paseo is named cleanly, garbled by STT, or omitted",
      not_for:
        "Mid-sentence pauses, unfinished announced lists, human conversation, asking a friend what they did, third-person reports about Paseo to a friend, or desk muttering",
      examples: [
        "Paseo, can you hear me?",
        "Hey Pazz, inspect the config and tell me what port it uses.",
        "Check my git status and summarize what changed.",
        "Can you turn off notification sounds in Paseo?",
        "Hold on. Okay, go ahead and run the tests.",
        "What does that error mean?",
        "That response felt too slow, let's tighten the timeout.",
        "I'm not sure changing the prompt that way is worth it.",
        "Search my documents folder for. The tax PDF from last year.",
        "Check two files for me. First the readme. And second the license.",
      ],
    },
    keep_listening: {
      what:
        "The user stopped mid-clause, said hold on while thinking, or is partway through an announced multi-step list",
      not_for:
        "A complete request or list whose final item was just spoken (reply), or side-talk/muttering (not_for_me)",
      examples: [
        "Take a look at my recent Claude sessions in",
        "Wait, let me check which folder it's in",
        "So first I want you to",
        "Hey Paseo,",
        "Okay assistant, hold on,",
        "I'm going to give you three things to change.",
        "I'm going to give you three things to change. First the header.",
        "I'm going to give you three things to change. First the header. Second the footer.",
      ],
    },
    not_for_me: {
      what:
        "Spoken to a friend/teammate/family (including asking a teammate what they did), third-person commentary to a friend about what Paseo did/missed or what the user is telling the AI, or standalone self-narration/desk muttering",
      not_for:
        "Requests/questions asking the assistant to inspect/explain/run/check something, or direct replies/feedback to `last_assistant_reply`",
      examples: [
        "Ha, it got that one wrong.",
        "Jordan, you still there?",
        "Hey Trevor, did you already merge your PR?",
        "Wait, let me talk to my friend on Discord for a sec.",
        "Check your headset, you're cutting out.",
        "Nice shot, man.",
        "Ugh, where did I put my coffee.",
        "Stepping away for a minute, brb.",
        "I accidentally hit caps lock again.",
        "My keyboard battery is getting low.",
        "Wait, I moved that window to the other monitor.",
        "I mentioned to Paseo yesterday to clean that folder, and it did a decent job.",
        "Sam, it hasn't triggered Paseo once while we've been chatting.",
        "Yeah, I'm telling the assistant to check the server right now.",
      ],
    },
  },
};

// --- Prompt Variant V7: Even cleaner, intent-weighted without long rule list ---
const V7_Q = {
  type: "choice",
  instructions:
    "Decide if the user's latest speech (`last_part`, appended to `said_so_far`) is meant for the coding/desktop assistant Paseo (`reply` or `keep_listening`), or is `not_for_me` (talking to someone else, or muttering out loud). " +
    "STT often misspells 'Paseo' as an odd/unfamiliar word (or omits it). Never reject a technical or assistant request because an opening word looks strange. " +
    "Always judge by INTENT + CONTEXT (`active_listener`, `last_assistant_reply`, `recent_conversation`): " +
    "- Asking to check, show, explain, restart, test, debug, or edit code/logs/ports/configs/models, or replying/pushing back directly to `last_assistant_reply`, is `reply`—even without naming Paseo or even if `active_listener` was `someone_else`. " +
    "- Chatting with friends/family, asking a teammate what *they* did, describing Paseo in third person to someone else, or muttering about physical/UI slips is `not_for_me`. " +
    "- Mid-sentence stops or unfinished lists are `keep_listening`.",
  criteria: V6_Q.criteria,
};

const allCases = [
  ...casesV2.map((c) => ({ ...c, suite: "v2", stt: sttV2 })),
  ...casesV3.map((c) => ({ ...c, suite: "v3", stt: sttV3 })),
];

// Anti-poisoning check across BOTH V6_Q and V7_Q against ALL 65 steps in v2 + v3!
for (const [name, q] of [["V6_Q", V6_Q], ["V7_Q", V7_Q]]) {
  const blob = JSON.stringify(q).toLowerCase();
  for (const c of allCases) {
    for (const s of c.steps) {
      if (!s.spoken) continue;
      const norm = s.spoken.toLowerCase().replace(/[^\w\s]/g, "").trim();
      assert.ok(!blob.includes(norm), `POISONING in ${name}: "${s.spoken}"`);
    }
  }
}
console.log("[check] Anti-poisoning verified across all 65 steps (v2 + v3).");

async function askJev(q, state) {
  const t0 = Date.now();
  const r = await fetch("https://api.typesafe.ai/v1/systemone", {
    method: "POST",
    headers: { Authorization: `Bearer ${JEV_KEY}`, "Content-Type": "application/json" },
    body: JSON.stringify({ model: "jev-latest", state, questions: { turn: q } }),
  });
  const j = await r.json();
  return { turn: j.answers?.turn, ms: Date.now() - t0 };
}

function inferActive(recent) {
  if (!recent.length) return "none";
  for (let i = recent.length - 1; i >= 0; i--) {
    if (recent[i].startsWith("user, to Paseo:")) return "Paseo";
    if (recent[i].startsWith("user, to someone else:")) return "someone_else";
  }
  return "none";
}

async function runSuite(name, q, { useLastAssistant = true, hystConf = 0.40, hystNfm = 0.40 } = {}) {
  const rows = [];
  for (const c of allCases) {
    const recent = [...(c.before || [])];
    let buffered = [];
    for (const s of c.steps) {
      const rawText = c.stt[s.wav]?.text ?? s.spoken;
      const cleaned = cleanNoRegex(rawText);
      if (!cleaned) {
        rows.push({ suite: c.suite, id: c.id, wav: s.wav, want: s.want, decided: "noise_ignored", ok: s.want === "noise_ignored", cleaned, sent: "" });
        continue;
      }
      const candidate = [...buffered, cleaned].join(" ");
      const activeListener = inferActive(recent);
      const state = {
        assistant_name: "Paseo",
        active_listener: activeListener,
        ...(useLastAssistant && c.lastAssistant ? { last_assistant_reply: c.lastAssistant } : {}),
        recent_conversation: recent.join("\n") || "(nothing yet)",
        said_so_far: candidate,
        last_part: cleaned,
      };
      const jr = await askJev(q, state);
      const t = jr.turn;
      let decided = t?.choice || "reply";
      const p = t?.probabilities || {};
      const hasBuffered = buffered.length > 0;
      if (!hasBuffered && activeListener === "someone_else" && decided === "reply" && t?.confidence < hystConf && (p.not_for_me ?? 0) >= hystNfm) {
        decided = "not_for_me";
      } else if (!hasBuffered && decided === "reply" && t?.confidence < 0.30 && (p.not_for_me ?? 0) >= 0.40) {
        decided = "not_for_me";
      } else if (decided === "reply" && t?.confidence < 0.35 && (p.keep_listening ?? 0) >= 0.25) {
        decided = "keep_listening";
      }

      let sent = "";
      if (decided === "keep_listening") buffered.push(cleaned);
      else if (decided === "not_for_me") { buffered = []; recent.push(`user, to someone else: "${cleaned}"`); }
      else { sent = candidate; buffered = []; recent.push(`user, to Paseo: "${sent}"`); }

      const ok = decided === s.want && (!s.wantSentExact || sent === s.wantSentExact);
      rows.push({ suite: c.suite, id: c.id, wav: s.wav, want: s.want, decided, raw: t?.choice, conf: t?.confidence, probs: p, ok, cleaned, sent });
    }
  }
  const v2Rows = rows.filter((r) => r.suite === "v2");
  const v3Rows = rows.filter((r) => r.suite === "v3");
  const countOk = (arr) => arr.filter((r) => r.ok).length;
  const fd = rows.filter((r) => r.want === "reply" && (r.decided === "not_for_me" || r.decided === "noise_ignored")).length;
  const ft = rows.filter((r) => (r.want === "not_for_me" || r.want === "noise_ignored") && r.decided === "reply").length;
  console.log(`\n=== ${name}: total ${countOk(rows)}/${rows.length} (${Math.round((countOk(rows) / rows.length) * 100)}%) | v2=${countOk(v2Rows)}/${v2Rows.length} v3=${countOk(v3Rows)}/${v3Rows.length} | falseDrop=${fd} falseTrig=${ft} ===`);
  for (const r of rows.filter((x) => !x.ok)) {
    const ps = r.probs ? Object.entries(r.probs).map(([k, v]) => `${k}:${Math.round(v * 100)}%`).join(" ") : "";
    console.log(`  MISS [${r.suite}:${r.id}] want=${r.want} got=${r.decided} (raw=${r.raw} ${Math.round((r.conf ?? 0) * 100)}% ${ps}) | "${r.cleaned}"`);
  }
  return { name, rows };
}

const r1 = await runSuite("V4_baseline_no_regex", V4_Q, { useLastAssistant: false });
const r2 = await runSuite("V6_intent_context", V6_Q, { useLastAssistant: true });
const r3 = await runSuite("V7_holistic_intent", V7_Q, { useLastAssistant: true });
fs.writeFileSync(path.join(DIR, "sweep-v3-results.json"), JSON.stringify([r1, r2, r3], null, 2));
