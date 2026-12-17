# Benchmark v2: Comprehensive Multi-Scenario Tuning

All files here test Paseo's exact 24 kHz mono WAV format across 35 scenarios (49 audio clips using Microsoft David & Zira at varied speeds, gain levels, and synthetic silence), with strict anti-poisoning checks guaranteeing zero held-out utterances appear in `../../gate.mjs`.

## Files

- `cases.json` — 35 held-out scenarios (49 steps): direct requests, technical terms, open feedback, 2/3/4-step pauses, active conversation follow-ups without saying "Paseo", Discord & family chatter, self-narration, third-person storytelling/hypotheticals about Paseo, rapid speaker switches, buffer isolation across interruptions, low-volume speech, and silence.
- `synth.ps1` & `wavs/` — Synthesizes all 49 WAVs at 24 kHz mono PCM.
- `run_stt_cache.mjs` & `stt-cache.json` — Benchmarks Whisper (`-mc 0 -sns --no-speech-thold 0.6` with empty vs. short prompt) against local CPU Parakeet v2 int8 on all 49 clips.
- `sweep.mjs` & `sweep-results.json` — Sweeps 3 prompt variants (`v3_current`, `v4_state_explicit`, `v5_compact`) x 2 buffer policies (`keep_across_nfm` vs. `clear_on_nfm`) x STT engines.
- `sweep_phase2.mjs` & `v4b-results.json` — Hard/fast/noisy technical audio comparison (`hard-wavs/`), probability/confidence threshold grid sweep, and `V4B_Q` comparison.
- `verify_final.mjs` & `live-e2e-results.json` — Full live HTTP end-to-end replay against `http://127.0.0.1:8093/v1/audio/transcriptions`.

## Key Findings

1. **Root cause of Whisper `"Pasen. Pasen. Pasen..."` & prompt hallucinations:** A long `WHISPER_PROMPT` plus default Whisper context carryover caused Whisper to echo prompt words on silence and risk repeating tokens. Switching Whisper to `-mc 0 -sns --no-speech-thold 0.6` with an empty default prompt eliminated prompt-echo hallucinations, and adding a `hybrid` Parakeet CPU fallback (`transcribeWavWithParakeet` whenever `isRepetitionLoop` triggers or Whisper fails) prevents any Whisper decoder loop from losing speech.
2. **Explicit `active_listener` state (`V4_Q`):** Passing `active_listener` (`Paseo` | `someone_else` | `none`) in `state` improved benchmark-v2 from `43/49` (88%) to `46/49` (94%) with `0` false drops and `0` side-chatter leaks, allowing natural follow-up opinions without saying "Paseo" when `active_listener` is `Paseo` while staying strict when talking on Discord.
3. **`clear_on_nfm` buffer policy:** Clearing un-flushed `keep_listening` fragments whenever `not_for_me` fires eliminated stale buffer contamination (`bufContam: 1 -> 0`).
4. **Low-confidence `reply -> keep_listening` guard:** When Jev returns `reply` with `confidence < 0.35` and `probabilities.keep_listening >= 0.25`, holding for the next segment reduced premature cuts (`3 -> 2`, reaching `47/49` = `96%` on `sweep_phase2`).
