import fs from "node:fs";
import path from "node:path";
import { TURN_Q } from "../../gate.mjs";

const COMPACT_TURN_Q = {
  type: "choice",
  instructions:
    "Classify whether the user's latest speech (`last_part`, appended to `said_so_far`) is a finished turn for coding/desktop assistant Paseo (`reply`), an unfinished turn/pause/list for Paseo (`keep_listening`), or speech not directed at Paseo (`not_for_me`, including chatting with others, third-person mentions/hypotheticals about Paseo, or desk muttering). Judge by intent and context (`active_listener`, `last_assistant_reply`, `recent_conversation`); STT often garbles or omits 'Paseo'.",
  criteria: {
    reply:
      "Finished request, question, feedback, follow-up to `last_assistant_reply`, or final item of a list meant for Paseo",
    keep_listening:
      "Unfinished clause, attention-getter, thinking pause, or non-final step of an announced multi-step list for Paseo",
    not_for_me:
      "Spoken to a person, third-person comment or hypothetical about Paseo/AI, or standalone desk muttering",
  },
};

const DIR = path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1"));
fs.writeFileSync(
  path.join(DIR, "dataset", "prompts.json"),
  JSON.stringify({ prod: TURN_Q, compact: COMPACT_TURN_Q }, null, 2),
);
console.log("Wrote dataset/prompts.json");
