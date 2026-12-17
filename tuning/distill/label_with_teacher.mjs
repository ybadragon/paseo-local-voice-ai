// Uses local Nemotron 3.5 Decision 8B + Paseo LoRA v2 (71/73 teacher) to generate
// calibrated soft probability targets on the 1,533 strictly disjoint train/val examples.
import fs from "node:fs";
import path from "node:path";
import { TURN_Q } from "../../gate.mjs";

const DIR = path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1"));
const DATA_DIR = path.join(DIR, "dataset");
const TEACHER_URL = process.env.TEACHER_URL || "http://127.0.0.1:30000/v1/systemone";
const MODEL = process.env.TEACHER_MODEL || "nemotron:paseo";
const CONCURRENCY = Number(process.env.CONCURRENCY || 6);

async function labelFile(inName, outName) {
  const rows = fs.readFileSync(path.join(DATA_DIR, inName), "utf8").trim().split(/\r?\n/).map((l) => JSON.parse(l));
  const out = new Array(rows.length);
  let nextIdx = 0;
  let done = 0;
  let agree = 0;
  const t0 = Date.now();

  async function worker() {
    while (true) {
      const idx = nextIdx++;
      if (idx >= rows.length) break;
      const row = rows[idx];
      const r = await fetch(TEACHER_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: MODEL, state: row.state, questions: { turn: TURN_Q } }),
        signal: AbortSignal.timeout(20000),
      });
      if (!r.ok) throw new Error(`HTTP ${r.status}: ${await r.text()}`);
      const j = await r.json();
      const t = j.answers?.turn;
      if (t?.choice === row.label) agree++;
      out[idx] = {
        ...row,
        teacher_choice: t?.choice,
        teacher_conf: t?.confidence,
        teacher_probs: t?.probabilities,
      };
      done++;
      if (done % 250 === 0 || done === rows.length) {
        const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
        console.log(`[${inName}] ${done}/${rows.length} (${elapsed}s) teacher_agree=${agree}/${done} (${(100 * agree / done).toFixed(1)}%)`);
      }
    }
  }

  await Promise.all(Array.from({ length: CONCURRENCY }, () => worker()));
  fs.writeFileSync(path.join(DATA_DIR, outName), out.map((x) => JSON.stringify(x)).join("\n") + "\n");
  console.log(`Saved ${outName} (${out.length} rows, teacher agree ${(100 * agree / out.length).toFixed(1)}%)`);
}

await labelFile("train_raw.jsonl", "train_distill.jsonl");
await labelFile("val_raw.jsonl", "val_distill.jsonl");
