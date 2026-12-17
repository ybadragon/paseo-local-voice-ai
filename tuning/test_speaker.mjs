import fs from "node:fs";
import { extractSpeakerEmbedding, cosineSimilarity } from "../speaker.mjs";

const clips = [
  { label: "David_01", path: "C:/Users/brian/paseo-jev-stt/tuning/benchmark-v2/wavs/01.wav" },
  { label: "David_03_fast", path: "C:/Users/brian/paseo-jev-stt/tuning/benchmark-v2/wavs/03.wav" },
  { label: "David_35_quiet", path: "C:/Users/brian/paseo-jev-stt/tuning/benchmark-v2/wavs/35_quiet.wav" },
  { label: "Zira_02", path: "C:/Users/brian/paseo-jev-stt/tuning/benchmark-v2/wavs/02.wav" },
  { label: "Zira_04_fast", path: "C:/Users/brian/paseo-jev-stt/tuning/benchmark-v2/wavs/04.wav" },
  { label: "Human_Female_0", path: "C:/Users/brian/.paseo/models/local-speech/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/test_wavs/0.wav" },
];

const embs = [];
for (const c of clips) {
  const res = extractSpeakerEmbedding(fs.readFileSync(c.path));
  console.log(`${c.label.padEnd(16)} dur=${res.durationSec.toFixed(2)}s rms=${res.rms.toFixed(4)} ms=${res.ms} dim=${res.embedding?.length}`);
  embs.push({ ...c, emb: res.embedding });
}

console.log("\nCosine similarity matrix vs David_01:");
for (const e of embs) {
  console.log(`  vs ${e.label.padEnd(16)}: ${cosineSimilarity(embs[0].emb, e.emb).toFixed(3)}`);
}
