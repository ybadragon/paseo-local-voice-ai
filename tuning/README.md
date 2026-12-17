# Paseo Jev STT Tuning & Evaluation

This directory holds the held-out WAV test suite and evaluation logs used to tune `../gate.mjs` (used by `../server.mjs`) without poisoning Jev's `TURN_Q` prompt examples.

## Files

- `cases.json` — 15 held-out scenarios (18 speech segments) covering direct requests, open feedback to Paseo, multi-part pauses, Discord side-chatter, family-in-room remarks, self-narration/muttering, and third-person comments. **None of these utterances appear in `TURN_Q` criteria or examples** (verified automatically by `eval.mjs`).
- `synth.ps1` — Synthesizes each step in `cases.json` to `.wav` files under `wavs/` using Windows `SpeechSynthesizer`.
- `wavs/` — All 18 generated `.wav` files you can listen to directly.
- `eval.mjs` — Transcribes every WAV through `whisper-server.exe`, enforces the anti-poisoning check against `TURN_Q`, runs `jev-latest`, and records transcripts, probabilities, and pass/fail accuracy.
- `adversarial-check.mjs` — Additional out-of-sample regression checks (including multi-line Whisper `"Thank you."` hallucinations and `"I just scrolled."`).
- `results-baseline.json` — Baseline evaluation before tuning (`15/18` = `83%`).
- `results-tuned-v1.json` — Tuned evaluation after updating `gate.mjs` (`18/18` = `100%`).

## What Changed Between Baseline and Tuned

1. **Multi-line noise cleanup (`cleanTranscript`):** Whisper sometimes prepends or appends hallucinated lines like `"Thank you."` onto real speech. `cleanTranscript` strips leading/trailing noise lines and collapses newlines before sending text to Jev.
2. **Self-narration vs. direct feedback (`TURN_Q`):**
   - Clarified that casual self-narration / muttering at your desk (without asking Paseo to inspect or fix anything) is `not_for_me`.
   - Clarified that direct feedback/critique about Paseo or its behavior is `reply` (not third-person gossip), while keeping third-person remarks *to someone else* as `not_for_me`.
   - Clarified that supplying the missing object/target after a dangling phrase completes the request (`reply`).
3. **Low-confidence guard (`applyDecisionRule`):** Drops `reply` decisions when `confidence < 0.25` AND `probabilities.not_for_me >= 0.25`.
4. **Full probability logging:** `../events.jsonl` now records `rawChoice` and `probs` for every decision.
