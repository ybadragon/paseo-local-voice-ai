import fs from "node:fs";
import path from "node:path";
import { TURN_Q, cleanTranscript, applyDecisionRule } from "../gate.mjs";

const ROOT = path.dirname(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1")));
let key = process.env.TYPESAFE_API_KEY;
if (!key) {
  for (const f of [path.join(ROOT, ".env")]) {
    try {
      const m = fs.readFileSync(f, "utf8").match(/^TYPESAFE_API_KEY\s*=\s*"?([^"\r\n]+)"?/m);
      if (m?.[1]) { key = m[1].trim(); break; }
    } catch {}
  }
}

const checks = [
  { raw: "I just scrolled.", want: "not_for_me" },
  { raw: "Thank you.\n Thank you.\n I think it definitely needs tuned, because I don't know that 20% is going to be reliable enough.", want: "reply" },
  { raw: "I'm going to grab some water, be right back.", want: "not_for_me" },
  { raw: "Wait, hold on, let me think about how to phrase this.", want: "keep_listening" },
  { raw: "Actually, stop the server and check the logs.", want: "reply" },
];

for (const c of checks) {
  const cleaned = cleanTranscript(c.raw);
  const r = await fetch("https://api.typesafe.ai/v1/systemone", {
    method: "POST",
    headers: { Authorization: `Bearer ${key}`, "Content-Type": "application/json" },
    body: JSON.stringify({
      model: "jev-latest",
      state: { assistant_name: "Paseo", recent_conversation: "(nothing yet)", said_so_far: cleaned, last_part: cleaned },
      questions: { turn: TURN_Q },
    }),
  });
  const j = await r.json();
  const t = j.answers?.turn;
  const decided = applyDecisionRule(t);
  const probs = t?.probabilities ? Object.entries(t.probabilities).map(([k, v]) => `${k}:${Math.round(v * 100)}%`).join(" ") : "";
  console.log(`${decided === c.want ? "OK  " : "MISS"} want=${c.want.padEnd(14)} got=${decided.padEnd(14)} conf=${Math.round((t?.confidence ?? 0) * 100)}% (${probs}) | "${cleaned}"`);
}
