// Multi-variant Jev prompt + STT + buffering + threshold sweep on benchmark-v2 (49 24kHz WAVs).
import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";
import { cleanTranscript } from "../../gate.mjs";

const DIR = path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1"));
const ROOT = path.dirname(path.dirname(DIR));
const cases = JSON.parse(fs.readFileSync(path.join(DIR, "cases.json"), "utf8"));
const sttCache = JSON.parse(fs.readFileSync(path.join(DIR, "stt-cache.json"), "utf8"));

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

// --- Prompt Variant 1: current gate.mjs ---
import { TURN_Q as V3_Q } from "../../gate.mjs";

// --- Prompt Variant 2: explicit conversation state + list/third-person clarity (zero overlap with cases.json!) ---
const V4_Q = {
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
    "4) Return `keep_listening` when `said_so_far` stops mid-phrase, announces a multi-item list whose final item has not arrived yet, pauses right after calling the assistant's name, or explicitly asks to hold on while thinking.",
  criteria: {
    reply: {
      what:
        "A finished question, command, coding/system request, feedback about the assistant, or conversational follow-up meant for Paseo—including when `last_part` completes a dangling phrase or finishes the last announced item of a list in `said_so_far`",
      not_for:
        "Incomplete clauses, announced lists missing their final items, talking to someone else, third-person remarks about Paseo, or personal desk muttering",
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
        "The user stopped mid-clause, paused right after calling Paseo's name, said hold on while thinking, or is partway through an announced multi-step list",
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

// --- Prompt Variant 3: concise intent-first prompt (also with active_listener) ---
const V5_Q = {
  type: "choice",
  instructions:
    "Decide if the user's latest speech segment (`last_part`, appended to `said_so_far`) should make the coding assistant Paseo reply now, keep listening for more, or ignore it (`not_for_me`). " +
    "`active_listener` is who they spoke to last (`Paseo`, `someone_else`, or `none`). " +
    "Treat incomplete sentences, thinking pauses, and unfinished multi-item lists as `keep_listening`. " +
    "Treat friend/Discord speech, family speech, third-person remarks about Paseo, and desk/UI muttering as `not_for_me`. " +
    "Treat completed questions, commands, coding tasks, and active-conversation follow-ups (when `active_listener` is `Paseo`) as `reply`.",
  criteria: V4_Q.criteria,
};

const VARIANTS = {
  v3_current: { q: V3_Q, includeActiveListener: false },
  v4_state_explicit: { q: V4_Q, includeActiveListener: true },
  v5_compact: { q: V5_Q, includeActiveListener: true },
};

// Strict anti-poisoning assertion across ALL variants & ALL 49 steps
for (const [vname, v] of Object.entries(VARIANTS)) {
  const blob = JSON.stringify(v.q).toLowerCase();
  for (const c of cases) {
    for (const s of c.steps) {
      if (!s.spoken) continue;
      const norm = s.spoken.toLowerCase().replace(/[^\w\s]/g, "").trim();
      assert.ok(!blob.includes(norm), `POISONING in ${vname}: "${s.spoken}"`);
    }
  }
}
console.log("[check] Anti-poisoning verified across all 3 prompt variants and all 49 held-out steps.");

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

function inferActiveListener(recent) {
  if (!recent.length) return "none";
  const last = recent[recent.length - 1];
  if (last.startsWith("user, to Paseo:")) return "Paseo";
  if (last.startsWith("user, to someone else:")) return "someone_else";
  return "none";
}

function scoreMetrics(rows) {
  let ok = 0, falseDrop = 0, falseTrigger = 0, prematureCut = 0, overHold = 0, bufferContam = 0;
  for (const r of rows) {
    if (r.ok) ok++;
    if (r.want === "reply" && (r.decided === "not_for_me" || r.decided === "noise_ignored")) falseDrop++;
    if ((r.want === "not_for_me" || r.want === "noise_ignored") && r.decided === "reply") falseTrigger++;
    if (r.want === "keep_listening" && r.decided === "reply") prematureCut++;
    if (r.want === "reply" && r.decided === "keep_listening") overHold++;
    if (r.wantSentExact && r.sent !== r.wantSentExact) bufferContam++;
  }
  return { ok, total: rows.length, acc: Number((ok / rows.length).toFixed(4)), falseDrop, falseTrigger, prematureCut, overHold, bufferContam };
}

async function runPromptEval(variantName, sttKey, bufferPolicy) {
  const variant = VARIANTS[variantName];
  const stt = sttCache[sttKey];
  const rows = [];

  for (const c of cases) {
    const recent = [...(c.before || [])];
    let buffered = [];
    let nfmStreak = 0;

    for (const s of c.steps) {
      const raw = stt[s.wav].text;
      const cleaned = cleanTranscript(raw);
      if (!cleaned) {
        const decided = "noise_ignored";
        rows.push({ id: c.id, wav: s.wav, want: s.want, decided, ok: decided === s.want, cleaned, sent: "", wantSentExact: s.wantSentExact });
        continue;
      }

      const candidate = [...buffered, cleaned].join(" ");
      const state = {
        assistant_name: "Paseo",
        ...(variant.includeActiveListener ? { active_listener: inferActiveListener(recent) } : {}),
        recent_conversation: recent.join("\n") || "(nothing yet)",
        said_so_far: candidate,
        last_part: cleaned,
      };
      const jr = await askJev(variant.q, state);
      const t = jr.turn;
      const decided = t?.choice || "reply";

      let sent = "";
      if (decided === "keep_listening") {
        buffered.push(cleaned);
        nfmStreak = 0;
      } else if (decided === "not_for_me") {
        nfmStreak++;
        if (bufferPolicy === "clear_on_nfm") buffered = [];
        else if (bufferPolicy === "clear_on_2_nfm" && nfmStreak >= 2) buffered = [];
        recent.push(`user, to someone else: "${cleaned}"`);
      } else {
        sent = candidate;
        buffered = [];
        nfmStreak = 0;
        recent.push(`user, to Paseo: "${sent}"`);
      }

      const ok = decided === s.want && (!s.wantSentExact || sent === s.wantSentExact);
      rows.push({
        id: c.id,
        wav: s.wav,
        want: s.want,
        decided,
        ok,
        conf: t?.confidence,
        probs: t?.probabilities,
        jevMs: jr.ms,
        cleaned,
        sent,
        wantSentExact: s.wantSentExact,
      });
    }
  }
  return { variantName, sttKey, bufferPolicy, metrics: scoreMetrics(rows), rows };
}

const experiments = [];
for (const vname of ["v3_current", "v4_state_explicit", "v5_compact"]) {
  for (const bp of ["keep_across_nfm", "clear_on_nfm"]) {
    const res = await runPromptEval(vname, "whisper_clean_noprompt", bp);
    experiments.push(res);
    console.log(`[exp] ${vname.padEnd(18)} stt=whisper_noprompt buf=${bp.padEnd(15)} -> ${res.metrics.ok}/${res.metrics.total} (${Math.round(res.metrics.acc * 100)}%) | falseDrop=${res.metrics.falseDrop} falseTrig=${res.metrics.falseTrigger} premCut=${res.metrics.prematureCut} overHold=${res.metrics.overHold} bufContam=${res.metrics.bufferContam}`);
  }
}

// Also run best prompt with parakeet_cpu & whisper_clean_shortprompt to compare STT engines end-to-end!
const bestWhisper = experiments.slice().sort((a, b) => b.metrics.acc - a.metrics.acc || a.metrics.falseDrop - b.metrics.falseDrop)[0];
for (const sttKey of ["whisper_clean_shortprompt", "parakeet_cpu"]) {
  const res = await runPromptEval(bestWhisper.variantName, sttKey, bestWhisper.bufferPolicy);
  experiments.push(res);
  console.log(`[exp] ${res.variantName.padEnd(18)} stt=${sttKey.padEnd(16)} buf=${res.bufferPolicy.padEnd(15)} -> ${res.metrics.ok}/${res.metrics.total} (${Math.round(res.metrics.acc * 100)}%) | falseDrop=${res.metrics.falseDrop} falseTrig=${res.metrics.falseTrigger} premCut=${res.metrics.prematureCut} overHold=${res.metrics.overHold} bufContam=${res.metrics.bufferContam}`);
}

fs.writeFileSync(path.join(DIR, "sweep-results.json"), JSON.stringify(experiments, null, 2));

// Print misses for the top experiment
const sorted = experiments.slice().sort((a, b) => b.metrics.ok - a.metrics.ok || a.metrics.falseDrop - b.metrics.falseDrop || a.metrics.falseTrigger - b.metrics.falseTrigger);
const top = sorted[0];
console.log(`\n=== TOP EXPERIMENT: ${top.variantName} + ${top.sttKey} + ${top.bufferPolicy} (${top.metrics.ok}/${top.metrics.total}) ===`);
for (const r of top.rows) {
  if (!r.ok) {
    const ps = r.probs ? Object.entries(r.probs).map(([k, v]) => `${k}:${Math.round(v * 100)}%`).join(" ") : "";
    console.log(`  MISS [${r.id}/${r.wav}] want=${r.want} got=${r.decided} conf=${Math.round((r.conf ?? 0) * 100)}% (${ps}) | "${r.cleaned}" | sent="${r.sent}"`);
  }
}
