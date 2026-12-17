// Side-by-side benchmark for Nemotron 3.5 Decision 8B (local /v1/systemone) vs Jev (api.typesafe.ai)
// Reuses the exact 65 held-out WAV steps (benchmark-v2 + benchmark-v3 cached STT) and 8 real logged utterances,
// plus production TURN_Q, cleanTranscript, inferActiveListener, and applyDecisionRule from ../../gate.mjs.
import fs from "node:fs";
import path from "node:path";
import { TURN_Q, cleanTranscript, inferActiveListener, applyDecisionRule } from "../../gate.mjs";

const DIR = path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1"));
const TUNING_DIR = path.dirname(DIR);
const ROOT = path.dirname(TUNING_DIR);

const casesV2 = JSON.parse(fs.readFileSync(path.join(TUNING_DIR, "benchmark-v2", "cases.json"), "utf8"));
const sttV2 = JSON.parse(fs.readFileSync(path.join(TUNING_DIR, "benchmark-v2", "stt-cache.json"), "utf8")).whisper_clean_noprompt;
const casesV3 = JSON.parse(fs.readFileSync(path.join(TUNING_DIR, "benchmark-v3", "cases.json"), "utf8").replace(/^\uFEFF/, ""));
const sttV3 = JSON.parse(fs.readFileSync(path.join(TUNING_DIR, "benchmark-v3", "stt-cache-v3.json"), "utf8"));

const allCases = [
  ...casesV2.map((c) => ({ ...c, suite: "v2", stt: sttV2 })),
  ...casesV3.map((c) => ({ ...c, suite: "v3", stt: sttV3 })),
];

// Exact 8 real historical human utterances from benchmark-v3/test_prompt_and_real.mjs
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

function findJevKey() {
  if (process.env.TYPESAFE_API_KEY) return process.env.TYPESAFE_API_KEY;
  for (const f of [path.join(ROOT, ".env")]) {
    try {
      const m = fs.readFileSync(f, "utf8").match(/^TYPESAFE_API_KEY\s*=\s*"?([^"\r\n]+)"?/m);
      if (m?.[1]) return m[1].trim();
    } catch {}
  }
  return "";
}

// Generic flattening for endpoints that require string values in criteria (no model-specific prompt edits).
function flattenQuestion(q) {
  const flatCriteria = {};
  for (const [k, v] of Object.entries(q.criteria || {})) {
    if (typeof v === "string" || v === null) {
      flatCriteria[k] = v;
    } else {
      const parts = [];
      if (v.what) parts.push(`What: ${v.what}`);
      if (v.not_for) parts.push(`Not for: ${v.not_for}`);
      if (Array.isArray(v.examples) && v.examples.length) {
        parts.push(`Examples: ${v.examples.map((e) => `"${e}"`).join("; ")}`);
      }
      flatCriteria[k] = parts.join(" | ");
    }
  }
  return { ...q, criteria: flatCriteria };
}

const GATE_URL = process.env.GATE_URL || "https://api.typesafe.ai/v1/systemone";
const GATE_MODEL = process.env.GATE_MODEL || "jev-latest";
const GATE_LABEL = process.env.GATE_LABEL || `${GATE_MODEL}@${new URL(GATE_URL).host}`;
const FLATTEN = process.env.FLATTEN_CRITERIA === "1";
const PROMPT_MODE = process.env.PROMPT_MODE || (FLATTEN ? "flat" : "prod");
const TIMEOUT_MS = Number(process.env.TIMEOUT_MS || 15000);
const OUT_JSON = process.env.OUT_JSON || "";
const NEED_AUTH = GATE_URL.includes("typesafe.ai");
const API_KEY = process.env.GATE_API_KEY ?? (NEED_AUTH ? findJevKey() : "");

if (NEED_AUTH && !API_KEY) {
  throw new Error("TYPESAFE_API_KEY not found for api.typesafe.ai");
}

const COMPACT_Q = JSON.parse(fs.readFileSync(path.join(DIR, "dataset", "prompts.json"), "utf8")).compact;
const QUESTION =
  PROMPT_MODE === "compact" ? COMPACT_Q : PROMPT_MODE === "flat" ? flattenQuestion(TURN_Q) : TURN_Q;

async function askGate(state) {
  const headers = { "Content-Type": "application/json" };
  if (API_KEY) headers.Authorization = `Bearer ${API_KEY}`;
  const t0 = performance.now();
  const r = await fetch(GATE_URL, {
    method: "POST",
    headers,
    body: JSON.stringify({ model: GATE_MODEL, state, questions: { turn: QUESTION } }),
    signal: AbortSignal.timeout(TIMEOUT_MS),
  });
  const raw = await r.text();
  const ms = performance.now() - t0;
  let j;
  try {
    j = JSON.parse(raw);
  } catch {
    j = { error: raw.slice(0, 400) };
  }
  if (!r.ok) {
    throw new Error(`HTTP ${r.status} from ${GATE_URL}: ${JSON.stringify(j).slice(0, 500)}`);
  }
  return { turn: j.answers?.turn, usage: j.usage, ms };
}

function pct(sorted, p) {
  if (!sorted.length) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx];
}

function latencyStats(msList) {
  const s = [...msList].sort((a, b) => a - b);
  const sum = s.reduce((a, b) => a + b, 0);
  return {
    n: s.length,
    min: Math.round(s[0] ?? 0),
    p50: Math.round(pct(s, 50)),
    mean: Math.round(s.length ? sum / s.length : 0),
    p95: Math.round(pct(s, 95)),
    max: Math.round(s[s.length - 1] ?? 0),
  };
}

async function runHeldOut({ useRule }) {
  const rows = [];
  const latencies = [];
  for (const c of allCases) {
    const recent = [...(c.before || [])];
    let buffered = [];
    for (const s of c.steps) {
      const rawText = c.stt[s.wav]?.text ?? s.spoken;
      const cleaned = cleanTranscript(rawText);
      if (!cleaned) {
        rows.push({
          suite: c.suite, id: c.id, wav: s.wav, want: s.want,
          decided: "noise_ignored", raw: "noise_ignored", ok: s.want === "noise_ignored",
          cleaned, sent: "", ms: 0,
        });
        continue;
      }
      const candidate = [...buffered, cleaned].join(" ");
      const activeListener = inferActiveListener(recent);
      const state = {
        assistant_name: "Paseo",
        active_listener: activeListener,
        ...(c.lastAssistant ? { last_assistant_reply: c.lastAssistant } : {}),
        recent_conversation: recent.join("\n") || "(nothing yet)",
        said_so_far: candidate,
        last_part: cleaned,
      };
      const jr = await askGate(state);
      latencies.push(jr.ms);
      const t = jr.turn;
      const rawChoice = t?.choice || "reply";
      const decided = useRule
        ? applyDecisionRule(t, { activeListener, hasBuffered: buffered.length > 0 })
        : rawChoice;

      let sent = "";
      if (decided === "keep_listening") {
        buffered.push(cleaned);
      } else if (decided === "not_for_me") {
        buffered = [];
        recent.push(`user, to someone else: "${cleaned}"`);
      } else {
        sent = candidate;
        buffered = [];
        recent.push(`user, to Paseo: "${sent}"`);
      }

      const ok = decided === s.want && (!s.wantSentExact || sent === s.wantSentExact);
      rows.push({
        suite: c.suite, id: c.id, wav: s.wav, want: s.want,
        decided, raw: rawChoice, conf: t?.confidence, probs: t?.probabilities || {},
        ok, cleaned, sent, ms: Math.round(jr.ms), usage: jr.usage,
      });
    }
  }
  const v2 = rows.filter((r) => r.suite === "v2");
  const v3 = rows.filter((r) => r.suite === "v3");
  const okCount = (arr) => arr.filter((r) => r.ok).length;
  const falseDrop = rows.filter((r) => r.want === "reply" && (r.decided === "not_for_me" || r.decided === "noise_ignored")).length;
  const falseTrig = rows.filter((r) => (r.want === "not_for_me" || r.want === "noise_ignored") && r.decided === "reply").length;
  return {
    summary: {
      totalOk: okCount(rows), total: rows.length, pct: +(100 * okCount(rows) / rows.length).toFixed(1),
      v2Ok: okCount(v2), v2Total: v2.length,
      v3Ok: okCount(v3), v3Total: v3.length,
      falseDrop, falseTrig,
      latency: latencyStats(latencies),
    },
    rows,
  };
}

async function runReal({ useRule }) {
  const rows = [];
  const latencies = [];
  for (const rc of realCases) {
    const state = {
      assistant_name: "Paseo",
      active_listener: rc.active,
      ...(rc.lastAssistant ? { last_assistant_reply: rc.lastAssistant } : {}),
      recent_conversation: rc.recent.join("\n"),
      said_so_far: rc.text,
      last_part: rc.text,
    };
    const jr = await askGate(state);
    latencies.push(jr.ms);
    const t = jr.turn;
    const rawChoice = t?.choice || "reply";
    const decided = useRule
      ? applyDecisionRule(t, { activeListener: rc.active, hasBuffered: false })
      : rawChoice;
    const ok = decided === rc.want;
    rows.push({
      name: rc.name, want: rc.want, decided, raw: rawChoice,
      conf: t?.confidence, probs: t?.probabilities || {},
      ok, text: rc.text, ms: Math.round(jr.ms), usage: jr.usage,
    });
  }
  const okCount = rows.filter((r) => r.ok).length;
  return {
    summary: {
      ok: okCount, total: rows.length,
      falseDrop: rows.filter((r) => r.want === "reply" && r.decided === "not_for_me").length,
      falseTrig: rows.filter((r) => r.want === "not_for_me" && r.decided === "reply").length,
      latency: latencyStats(latencies),
    },
    rows,
  };
}

console.log(`=== Benchmark: ${GATE_LABEL} | url=${GATE_URL} | model=${GATE_MODEL} | prompt=${PROMPT_MODE} ===`);

// Warmup call (excluded from latency stats, reported separately)
const warmup = await askGate({
  assistant_name: "Paseo",
  active_listener: "none",
  recent_conversation: "(nothing yet)",
  said_so_far: "Paseo, can you hear me?",
  last_part: "Paseo, can you hear me?",
});
console.log(`[warmup] ${Math.round(warmup.ms)}ms choice=${warmup.turn?.choice} conf=${warmup.turn?.confidence?.toFixed?.(3)} usage=${JSON.stringify(warmup.usage || null)}`);

const heldRaw = await runHeldOut({ useRule: false });
const heldRule = await runHeldOut({ useRule: true });
const realRaw = await runReal({ useRule: false });
const realRule = await runReal({ useRule: true });

function printSummary(tag, res) {
  const s = res.summary;
  console.log(`\n[${tag}] total=${s.totalOk}/${s.total} (${s.pct}%) | v2=${s.v2Ok}/${s.v2Total} v3=${s.v3Ok}/${s.v3Total} | falseDrop=${s.falseDrop} falseTrig=${s.falseTrig} | latency(ms) min=${s.latency.min} p50=${s.latency.p50} mean=${s.latency.mean} p95=${s.latency.p95} max=${s.latency.max}`);
  for (const r of res.rows.filter((x) => !x.ok)) {
    const ps = Object.entries(r.probs || {}).map(([k, v]) => `${k}:${Math.round(v * 100)}%`).join(" ");
    console.log(`  MISS [${r.suite}:${r.id}] want=${r.want} got=${r.decided} (raw=${r.raw} conf=${Math.round((r.conf ?? 0) * 100)}% ${ps}) ${r.ms}ms | "${r.cleaned}"`);
  }
}

printSummary("HELD-OUT RAW", heldRaw);
printSummary("HELD-OUT POST-RULE", heldRule);

for (const [tag, res] of [["REAL-8 RAW", realRaw], ["REAL-8 POST-RULE", realRule]]) {
  const s = res.summary;
  console.log(`\n[${tag}] ${s.ok}/${s.total} | falseDrop=${s.falseDrop} falseTrig=${s.falseTrig} | latency(ms) min=${s.latency.min} p50=${s.latency.p50} p95=${s.latency.p95}`);
  for (const r of res.rows) {
    const ps = Object.entries(r.probs || {}).map(([k, v]) => `${k}:${Math.round(v * 100)}%`).join(" ");
    console.log(`  ${r.ok ? "OK  " : "MISS"} [${r.name.padEnd(22)}] want=${r.want.padEnd(10)} got=${r.decided.padEnd(10)} (raw=${r.raw} conf=${Math.round((r.conf ?? 0) * 100)}% ${ps}) ${r.ms}ms`);
  }
}

if (OUT_JSON) {
  fs.writeFileSync(OUT_JSON, JSON.stringify({
    label: GATE_LABEL, url: GATE_URL, model: GATE_MODEL, flatten: FLATTEN,
    warmupMs: Math.round(warmup.ms), warmupUsage: warmup.usage || null,
    heldRaw, heldRule, realRaw, realRule,
  }, null, 2));
  console.log(`\nSaved results to ${OUT_JSON}`);
}
