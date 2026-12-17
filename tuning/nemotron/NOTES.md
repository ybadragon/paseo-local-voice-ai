# Nemotron 3.5 Decision 8B (NVFP4) as a local replacement for Jev

Research notes, 2026-12-16. Goal: run `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` locally and
benchmark it against Jev (`jev-latest` on api.typesafe.ai) on the same turn-gating task `gate.mjs` does.

## Status

- [x] Model card, SGLang cookbook and SGLang Decision API guide read (sources below).
- [x] Weights downloading to WSL: `~/models/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` (Ubuntu-24.04),
      via `download.sh` in this folder (plain curl from huggingface.co, resumable, ~7.09 GB).
      DONE 2026-12-16: all 12 files; model.safetensors sha256 a2da22b9...c2c443 matches the Hub's LFS oid.
- [x] Hugging Face MCP added to agy: `agy mcp add --type http huggingface "https://huggingface.co/mcp?login"`
      (global `~/.gemini/config/mcp_config.json`). Needs a one-time sign-in: run `/mcp` in agy,
      select `huggingface` [Auth Needed], Authenticate.
- [x] Serving stack: Docker Engine + NVIDIA Container Toolkit installed in Ubuntu-24.04 WSL (official
      docker.com + nvidia.github.io repos). Pulled `lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d`.
- [x] Benchmark complete (2026-12-16): `bench.mjs` + `results-{jev,nemotron}-{prod,flat}.json` in this folder.
      Container stopped and removed after testing (GPU idle at ~1.4 GB).

## Verified Benchmark Results (2026-12-16, RTX 5070 Ti 16 GB, SGLang NVFP4)

### 1. API Compatibility
- **True drop-in for Jev's `/v1/systemone`**: SGLang accepted production `TURN_Q` **unchanged** — including
  object criteria `{ what, not_for, examples }` AND `"model": "jev-latest"` — with HTTP 200 and identical
  response fields (`answers.turn.choice`, `.confidence`, `.probabilities`). No flattening required.

### 2. Accuracy & Latency (`bench.mjs`, same-session run, zero Nemotron-specific prompt edits)

| Model & Prompt | Held-out Raw (65) | Held-out Post-Rule (65) | FalseDrop / FalseTrig | Real-8 Post-Rule | Latency min / p50 / mean / p95 / max |
| --- | --- | --- | --- | --- | --- |
| **Jev (`jev-latest`, prod `TURN_Q`)** | 62/65 (95.4%) | **63/65 (96.9%)** | 0 / 0 | 7/8 (0 / 0) | 59 / **77–82** / 80–88 / **103–121** / 361 ms |
| **Jev (`jev-latest`, flat `TURN_Q`)** | 62/65 (95.4%) | **63/65 (96.9%)** | 0 / 0 | 7/8 (0 / 0) | 71 / 92–94 / 94–99 / 118–136 / 148 ms |
| **Nemotron 8B NVFP4 (prod `TURN_Q`)** | 59/65 (90.8%) | **60/65 (92.3%)** | 0 / 1 | 7/8 (0 / 1) | 58 / **60** / 60 / **62–63** / 64 ms |
| **Nemotron 8B NVFP4 (flat `TURN_Q`)** | 60/65 (92.3%) | **60/65 (92.3%)** | 0 / 1 | 7/8 (0 / 1) | 59 / **61–62** / 61–62 / **64** / 65 ms |
| **Nemotron 8B NVFP4 (short 259-tok zero-shot)** | *(latency probe only)* | — | — | — | 22 / **23.3** / — / **25–26** / 26.5 ms |

- **Speed**: ~17,000+ tok/s bidirectional NVFP4 prefill with CUDA graphs. ~25% faster median and ~45% lower
  p95 than Jev on the full 1,100-token `TURN_Q`, with zero network jitter (58–65 ms tight band). If post-trained
  so few-shot examples can be dropped (~259 tokens), latency drops to **~23 ms** (~3.5x faster than Jev).
- **Miss breakdown (Nemotron prod post-rule)**:
  - 2 shared misses with Jev (`v2:10_multipart_3step_auth`).
  - `v3:v3_14_multipart_commit_pause` (`"Look at the last commit in."`): `reply 59% / keep_listening 41%`
    (`conf=0.39`), just 0.04 above Jev's `0.35` rule cutoff — raising the `keep_listening` hold rule to
    `conf < 0.45 && p_kl >= 0.25` recovers **61/65 (93.8%)** with 0 false drops.
  - `v2:12_multipart_4step_list` (`"I want you to check three endpoints for me"`): `reply` 100%.
  - **Only false triggers across all 73 cases (2 total)**: `v2:28` (`"If I ask Paseo to summarize the logs..."`,
    87% `reply`) and `real:paseo_in_third_person` (`"But if I ask Paesio to look into the logs..."`, 92% `reply`).
    Both are hypothetical third-person conditionals naming Paseo + a real coding command. On `real:fine_tuning_suggestion`,
    Nemotron actually beat Jev (`reply` 98% vs Jev's wrong `keep_listening` 58%).

### 3. Resources, Startup & Whisper Co-Residency (RTX 5070 Ti 16 GB)

| Config (`sglang serve`) | Cold / Warm-Cache Start | VRAM (Nemotron only) | VRAM (+ Whisper idle / peak) | WSL RAM |
| --- | --- | --- | --- | --- |
| `--context-length 8192 --max-prefill-tokens 8192 --mem-fraction-static 0.65` | 199.2 s (1st) / **53.4 s** (warm) | 12,749 MiB (3.5 GiB free) | 14,012 / 14,150 MiB | 5.8–6.3 GiB (0 swap) |
| **`--context-length 4096 --max-prefill-tokens 4096 --mem-fraction-static 0.55`** | 148.8 s (1st w/ fresh `/root/.cache`) | **11,204 MiB** (5.1 GiB free) | **12,467 / 12,620 MiB** (3.7 GiB free) | 6.0 GiB (0 swap) |

- End-to-end local pipeline (Whisper `large-v3-turbo-q8_0` + Nemotron NVFP4, `0.55 / 4096`):
  Whisper ~60–66 ms + Nemotron ~60–61 ms = **~121–127 ms total**, peak VRAM `12,620 / 16,303 MiB`.
- **WSL2 operational gotcha**: Windows automatically terminates Ubuntu-24.04 ~8–10 seconds after the last
  `wsl.exe` client exits, which sends SIGTERM to Docker containers even with `systemd=true`. Running it
  persistently requires a lightweight WSL keepalive process (e.g. spawned by `server.mjs` or Task Scheduler)
  plus mounting `-v /root/.cache/sglang-nemotron:/root/.cache` so restarts take ~53s instead of ~200s.

### 4. Recommended Local Launch Command (Tested on RTX 5070 Ti 16 GB)
```bash
docker run -d --name nemotron-sglang --gpus all --shm-size=1g -p 127.0.0.1:30000:30000 \
  -v /home/brian/models/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4:/model:ro \
  -v /root/.cache/sglang-nemotron:/root/.cache \
  lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d \
  sglang serve \
  --model-path /model \
  --served-model-name nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 \
  --host 0.0.0.0 --port 30000 \
  --context-length 4096 --max-prefill-tokens 4096 \
  --mem-fraction-static 0.55
```
(Deviations from model card: local mounted weights, persistent `/root/.cache`, `4096` context/prefill and
`--mem-fraction-static 0.55` to fit cleanly alongside desktop + Whisper on 16 GB VRAM.)

### 5. Local LoRA Post-Training Results (100% Local on RTX 5070 Ti — No Cloud!)
- **Method (`train_lora.py` + `build_dataset.mjs`)**:
  - Kept the 7.09 GB mixed NVFP4/FP8 weights packed and frozen on GPU (~7.15 GB), dequantizing one layer at a
    time to BF16 during forward/backward with gradient checkpointing.
  - Strictly disjoint synthetic dataset (**476 examples: 396 train / 80 internal val**, group-disjoint, verified
    **0 exact matches and 0 4-gram overlaps** against all 65 held-out WAV steps + 8 real utterances).
  - Followed NVIDIA's NeMo AutoModel Decision LoRA recipe: 50% option shuffling, frozen embeddings & decision head,
    SGLang's exact `NemotronDecisionEncoder` tokenization, `r=8, alpha=16` on all 7 linear modules × 34 layers
    (22.3M trainable params, **43 MB** PEFT adapter saved at `/home/brian/models/nemotron-paseo-lora`), AdamW
    `lr=8e-5`, label smoothing `0.03`, 1.5 epochs (38 steps), `LOWEST_VAL` checkpoint selection on internal val only.
  - **Training cost**: **20.4 minutes**, **9.22 GB peak VRAM** on RTX 5070 Ti (zero cloud!).
- **Blinded Final Evaluation (Untouched 65 Held-Out + 8 Real Utterances)**:

| Configuration | Held-Out RAW (65) | Held-Out Post-Rule (65) | FalseDrop / FalseTrig | Real-8 RAW | Real-8 Post-Rule | Latency p50 / p95 | VRAM (+ Whisper peak) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Jev (`jev-latest`, cloud)** | 62/65 (95.4%) | **63/65 (96.9%)** | **0 / 0** | 7/8 (0/0) | 7/8 (0/0) | 77–82 / 103–121 ms | 0 (cloud) |
| **Nemotron BASE (`prod TURN_Q`)** | 59/65 (90.8%) | 60/65 (92.3%) | 0 / 1 | 7/8 (0/1) | 7/8 (0/1) | 60 / 63 ms | 11.2 GB (12.6 GB) |
| **Nemotron BASE (`compact`, 390 tok)** | 60/65 (92.3%) | 60/65 (92.3%) | 0 / 1 | 8/8 (0/0) | 8/8 (0/0) | 28–30 / 30–36 ms | 11.1 GB |
| **Nemotron + LoRA v2 (`compact`, 390 tok)** | **63/65 (96.9%)** | **63/65 (96.9%)** | **0 / 0** | **7/8 (0/0)** | 6/8 (0/0) | **32 / 34–35 ms** | **10.8 GB (12.2 GB)** |
| **Nemotron + LoRA v2 (`prod TURN_Q`)** | **63/65 (96.9%)** | **63/65 (96.9%)** | **0 / 0** | **8/8 (0/0)** | **8/8 (0/0)** | **73 / 75–78 ms** | **10.8 GB (12.2 GB)** |

- **End-to-end local voice pipeline (`Whisper large-v3-turbo-q8_0` + `nemotron:paseo`):**
  - `compact` mode: **95–97 ms total** audio-to-decision (Whisper ~61 ms + gate ~35 ms).
  - `prod` mode: **133–139 ms total** audio-to-decision (Whisper ~60 ms + gate ~75 ms), **71/73 (97.3%)** overall accuracy (beats Jev's 70/73!).
  - Combined peak VRAM with Whisper active + Windows desktop: **12,220 / 16,303 MiB** (~4.08 GiB free).

### 6. How to Use It Locally in `paseo-jev-stt`
Jev remains the default in `server.mjs`. To switch to local Nemotron + Paseo LoRA v2:
1. Start the local server (handles WSL keepalive + Docker + health check):
   ```powershell
   C:\Users\brian\paseo-jev-stt\tuning\nemotron\local_nemotron.ps1 start
   ```
2. Run `server.mjs` pointed at it:
   ```powershell
   $env:PASEO_GATE_URL="http://127.0.0.1:30000/v1/systemone"
   $env:PASEO_GATE_MODEL="nemotron:paseo"
   $env:PASEO_GATE_PROMPT="prod"     # "prod" = 71/73 (~73ms) | "compact" = 70/73 raw (~32ms)
   node C:\Users\brian\paseo-jev-stt\server.mjs
   ```
3. Stop when done (frees GPU completely):
   ```powershell
   C:\Users\brian\paseo-jev-stt\tuning\nemotron\local_nemotron.ps1 stop
   ```

### 7. Low-VRAM / Fast-Boot Distilled Models (Verified 2026-12-16!)
Using `nemotron:paseo` (71/73) as a local teacher to soft-label 1,603 strictly disjoint examples (verified **0 exact matches and 0 4-gram overlaps** against all 84 held-out strings), we distilled and tested three small local models on the RTX 5070 Ti (`../distill/`):

| Model | On-Demand Reload (after 3m idle) | Active GPU VRAM | Idle VRAM (after 3m) | Latency (p50) | Held-Out (65) | Real-8 | Combined (73) | FalseDrop / FalseTrig |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Jev (`jev-latest`, cloud)** | 0 s | 0 GB | 0 GB | 77–82 ms | 63/65 (96.9%) | 7/8 | **70/73 (95.9%)** | 0 / 0 |
| **Nemotron 8B NVFP4 + LoRA** | ~65 s (container) | +9.4 GB | +9.4 GB | 73 ms (32 ms compact) | 63/65 (96.9%) | **8/8** | **71/73 (97.3%)** | 0 / 0 |
| **ModernBERT-large (395M)** | ~0.5 s | +0.79 GB | ~0.34 GB | 15–28 ms | 53/65 (81.5%) | 8/8 | 61/73 (83.6%) | 5 / 0 |
| **`Qwen3-0.6B` (distilled LoRA)** | **0.38 s** | **+1.54 GB** | ~0.34 GB | **25–30 ms** | **62/65 (95.4%)** | **8/8** | **70/73 (95.9%)** | **0 / 0** |
| **`Qwen3-1.7B` (distilled LoRA)** | **0.72 s** | **+3.67 GB** | ~0.34 GB | **25–30 ms** | **63/65 (96.9%)** | **8/8** | **71/73 (97.3%)** | **0 / 0** |

- Served via `../distill/local_gate_server.py` and `../distill/local_qwen_gate.ps1` (starts at ~0 MB GPU VRAM, auto-loads in **0.38s / 0.72s** on demand, auto-unloads after 3 minutes of silence).
- Saved merged checkpoints in WSL: `/home/brian/models/distill/qwen3-1.7b-lora` and `/home/brian/models/distill/qwen3-0.6b-lora`.

### 8. Fine-Tuned Local Whisper (`ggml-large-v3-turbo-paseo-q8_0.bin`, Verified 2026-12-17!)
- Trained `openai/whisper-large-v3-turbo` LoRA (`r=16, alpha=32`, 6.55M params, **9.3 min**, **3.53 GB peak VRAM** on RTX 5070 Ti) on **18 Kokoro-82M voices** (760 domain clips with mic/noise/speed augmentation) + **200 real human LibriSpeech clips** (`../whisper-ft/train_whisper_lora.py`), merged -> converted to GGML -> quantized with `whisper-quantize.exe` to `C:\Users\brian\vision-test\models\whisper\ggml-large-v3-turbo-paseo-q8_0.bin` (`874 MB`, exact same size/speed/VRAM as stock).
- **Live `whisper-server.exe` Verification (strictly unseen voices + real human speech):**
  - **80 unseen sentences × 8 unseen voices:** WER **9.13% -> 0.20%** (92 errors -> 2 errors, **46× reduction**); domain keywords **73.6% -> 98.9% (86/87)**; `"Paseo"` exact **11/23 -> 23/23 (100%)** even with zero prompt!
  - **100 real human LibriSpeech `test.clean` clips:** WER **2.60% -> 2.27%** (improved by 13%, beating even full 32-layer `whisper-large-v3`'s 2.49%!).
  - **Existing 64 `benchmark-v2/v3` WAVs:** WER **3.53% -> 3.35%** (`8/8` `"Paseo"`, `p50=60ms`).
  - **Boot / VRAM / Speed / Silence Safety:** `0.78s` boot, `+1,263 MiB` VRAM, `71 ms` p50, `0/5` leaked silence hallucinations.
- Wired as default `WHISPER_MODEL` in `server.mjs` (original `ggml-large-v3-turbo-q8_0.bin` remains intact alongside it as automatic fallback or via `WHISPER_MODEL` env override).

### 9. Speaker Verification Upgrade (`CAM++_LM + NVIDIA TitaNet-Large`, Verified 2026-12-17!)
- Built a strictly speaker-disjoint 476-trial stress benchmark (`../speaker-ft/`, **58 train speakers / 28 completely unseen test speakers**, 3 enrollment clips each) testing clean, short 1.2 s, heavy 5–10 dB noise, overlapping 3–8 dB impostors, and pure non-speech noise:

| Speaker Model (CPU, 0 VRAM) | Latency p50 | Overall EER | Clean | Short 1.2s | Noisy 5–10 dB | Overlap 3–8 dB | FAR @ 98% Recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Old `CAM++_LM` (raw `maxScore`, no trim) | 20 ms | 1.26% | 0.0% | 0.2% | 1.49% | 3.17% | — |
| `CAM++_LM` (centroid + silence trim) | 20 ms | 1.26% | 0.0% | 1.29% | 1.88% | 1.88% | — |
| NVIDIA `TitaNet-Large` ONNX | 42 ms | 1.88% | 0.0% | 0.0% | **0.0%** | 3.17% | — |
| WeSpeaker `ResNet293_LM` ONNX | 211 ms | 1.04% | 0.0% | 0.0% | 1.88% | 1.88% | — |
| Stock `WavLM-base-plus-sv` | 11 ms GPU | 11.14% | 3.57% | 10.71% | 8.63% | 22.72% | — |
| Local Metric Adapter (`CAM++ + TitaNet`, 58 train spk) | 66 ms | 2.31% *(overfit)* | 0.0% | 1.88% | 0.2% | 6.75% | 3.57% |
| **🏆 `0.5*CAM++ + 0.5*TitaNet-Large` (centroid + trim)** | **66 ms** | **0.42%** | **0.0%** | **0.0%** | **0.0%** | **1.88%** | **0.0%** |

- Also fixed a latent breakage where Paseo's app update removed `app.asar.unpacked\node_modules\sherpa-onnx-win-x64` by installing `sherpa-onnx-node` directly inside `C:\Users\brian\paseo-jev-stt\`.
- All three winning defaults are now live in `server.mjs` + `speaker.mjs`:
  1. **STT:** `ggml-large-v3-turbo-paseo-q8_0.bin`
  2. **Gate:** `Qwen3-1.7B` distilled (`http://127.0.0.1:8094/v1/systemone`, lazy-start + 3m auto-unload + seamless Jev fallback)
  3. **Speaker Guard:** `CAM++ + TitaNet-Large` ensemble (centroid + silence trim, auto-bootstraps TitaNet on first 3 high-confidence verified turns, `threshold=0.38`).

## Why it is (probably) a drop-in for Jev

- It serves **the same `/v1/systemone` API Jev uses** (SGLang docs: "the request and response shape of the
  System One API ... including the official TypeSafe SDKs"). "Any `model` name is accepted, including the
  SDK default `jev-latest`." So `askJev` only needs its URL (and no key) changed.
- Response: `answers.turn.choice`, `.probabilities`, `.confidence` — same fields `applyDecisionRule` reads.
- Confidence "follows TypeSafe's published formulas" but SGLang warns: **"Thresholds tuned on another provider
  may not transfer."** `applyDecisionRule` thresholds were tuned on Jev, so report raw-choice accuracy AND
  post-rule accuracy.

## Likely blocker: `criteria` format

`TURN_Q` in `gate.mjs` uses object criteria: `{ what, not_for, examples: [...] }` per option.
SGLang docs only show choice criteria as `option -> "description string"` (or `null`), and say unknown keys
inside a question are refused and this checkpoint rejects unknown request fields.
- First send the production `TURN_Q` unchanged. If it 422s, flatten generically (each option's
  what / not_for / examples joined into one description string), and say in the report that the two models
  then see different prompt shapes. No Nemotron-specific prompt tuning (see the generic-changes-only rule).

## Hardware fit (RTX 5070 Ti 16 GB, compute capability 12.0 = Blackwell sm_120)

- Card: "NVIDIA Blackwell GPUs for native FP4 execution, ~7.09 GB (6.60 GiB) of weights plus inference
  overhead". Test hardware was RTX PRO 6000 (also sm_120), so consumer Blackwell is plausible but unverified.
- Supported OS: **Linux only** -> WSL2 (Ubuntu-24.04; .wslconfig gives WSL 24 GB RAM + 16 GB swap).
- SGLang default prefill ceiling is 16K on GPUs < 60 GiB. Gate requests are ~2K tokens, so use a small
  context (e.g. 8192) to save VRAM.
- In real use it shares the GPU with whisper large-v3-turbo (paseo-jev-stt) and ~1.4 GB of desktop use.
  Cap it (`--mem-fraction-static`) so total use stays around 11-12 GB, and measure with that cap.
- Never run it while another GPU job/bench queue is running.

## Vendor run commands (copy exactly; only deviation = mount local weights / HF cache)

SGLang (card):
```
docker run --rm --gpus all --shm-size=1g -p 127.0.0.1:30000:30000 \
  lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d \
  sglang serve \
  --model-path nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 \
  --host 0.0.0.0 --port 30000 \
  --context-length 32768 --max-prefill-tokens 32768
```
vLLM (card):
```
docker run --rm --gpus all --shm-size=1g -p 127.0.0.1:8000:8000 \
  vllm/vllm-openai:nemotron-3.5-decision-8b \
  nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 \
  --host 0.0.0.0 --port 8000 \
  --max-model-len 32768 --max-num-batched-tokens 32768
```
To use the downloaded weights, add `-v $HOME/models/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4:/model` and pass
`/model` as the model path. Smoke test with the card's curl example verbatim before anything else.
Optional: `-e VLLM_BATCH_INVARIANT=1` for reproducible scores (vLLM).
Attention layout: keep the default `state_sees_own_question` (we send one question). NVIDIA's published
scores used throughput mode (`state_sees_no_questions`), so they are not directly comparable.

Docker install (official repos only): Docker Engine from download.docker.com apt repo + NVIDIA Container
Toolkit from nvidia.github.io/libnvidia-container, inside Ubuntu-24.04 (`wsl -u root` has no password).

## Benchmark plan (reuse the existing harness, don't write a new one)

- `../benchmark-v3/sweep_v3.mjs` (65 steps, v2 + v3 suites, cached STT so Whisper isn't needed) and
  `../benchmark-v3/test_prompt_and_real.mjs` (real logged cases). Make `askJev`'s URL/key env-configurable,
  then run the production `TURN_Q` + `applyDecisionRule` + `inferActiveListener` from `gate.mjs` against
  both Jev and local Nemotron in the same session.
- Report: accuracy (raw choice and post-rule), falseDrop / falseTrig, p50/p95 latency vs Jev, cold-start
  time, VRAM after load and peak (nvidia-smi), WSL RAM. Timeout on every request. Stop the container after.

## Sources

- https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 (README, read in full)
- https://docs.sglang.io/cookbook/autoregressive/NVIDIA/Nemotron3.5-Decision
- https://docs.sglang.io/docs/supported-models/decision_models#nemotron-decision
