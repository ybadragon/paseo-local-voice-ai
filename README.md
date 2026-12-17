# Paseo Local Voice AI (`paseo-jev-stt`)

A 100% local, real-time 3-stage voice pipeline built, post-trained, distilled, benchmarked, and deployed on a **single consumer GPU (RTX 5070 Ti 16 GB VRAM, $0 cloud)** to replace cloud voice-gating and stock speech recognition for a hands-free AI coding assistant.

> **Start here for the full engineering story & benchmarks:** open [`tuning/report.html`](tuning/report.html) locally in any browser (single self-contained file — also attached directly to the [latest GitHub Release](../../releases/latest) for 1-click download).

---

## Architecture & Headline Results

| Stage | Purpose | Winning Local Model | Hardware & Budget | Blind Benchmark Result |
| --- | --- | --- | --- | --- |
| **1. Speaker Verification** | Ignore TV / room voices before STT runs | `0.5 × CAM++_LM + 0.5 × NVIDIA TitaNet-Large` (silence trim + centroid) | CPU only • **0 GB VRAM** • 66 ms | **0.42% EER** (3× lower than old 1.26%), **0.0% FAR @ 98% recall** across 476 unseen-speaker trials |
| **2. Speech-to-Text (STT)** | Transcribe mic audio accurately for dev/AI vocabulary | Fine-tuned `whisper-large-v3-turbo` LoRA → `ggml-q8_0` (`834 MB`) | GPU • 1.26 GB • 0.78 s boot • 71 ms | **0.20% domain WER** (down from 9.13%, 46× fewer errors; `"Paseo"` 48% → 100%); **2.27%** real-human LibriSpeech (beat stock 2.60% & full `large-v3` 2.49%) |
| **3. Turn & Addressee Gate** | Classify `reply` / `keep_listening` / `not_for_me` | Knowledge-distilled `Qwen3-1.7B` (merged LoRA from 8B Nemotron teacher) | GPU • 3.67 GB active / 0.34 GB idle • **0.72 s wakeup** • ~25–30 ms | **71 / 73 (97.3%)** blind accuracy (beat cloud Jev 70/73, 0 false drops, 0 false triggers) |

Both GPU models automatically unload after **3 minutes of silence**, returning VRAM to ~0.34 GB idle and waking back up in under 1 second on the next spoken turn.

---

## Repository Layout

```text
.
├── server.mjs                       # Local HTTP voice proxy (port 8093) wiring all 3 local stages
├── gate.mjs                         # Turn-gating prompt schema, state builder & post-decision rules
├── speaker.mjs                      # Stage 1 CPU speaker verification (CAM++ + TitaNet-Large ensemble)
├── test.mjs                         # Smoke tests
├── package.json                     # Self-contained sherpa-onnx-node dependency
└── tuning/
    ├── report.html                  # Full self-contained HTML engineering case study, timeline & glossary
    ├── nemotron/                    # Phase 1: Nemotron 3.5 Decision 8B NVFP4 bench + local LoRA trainer + NOTES.md
    ├── distill/                     # Phase 2: Teacher soft-labeling, Qwen3-1.7B/0.6B distillation & FastAPI auto-unload server
    ├── whisper-ft/                  # Phase 3: Kokoro-82M multi-voice synth + LibriSpeech Whisper LoRA + GGML Q8_0 verification
    ├── speaker-ft/                  # Phase 4: 476-trial unseen-speaker stress suite, ablations & ensemble benchmarks
    └── benchmark-v2/, benchmark-v3/ # Strictly held-out 65-step WAV evaluation harness
```

---

## Downloading the Trained Models (GitHub Releases)

Model binaries are stored in the **`v1.0.0` GitHub Release** (outside git history):

| Release Asset | Size | Where to Place It |
| --- | --- | --- |
| `report.html` | ~75 KB | Open directly in any browser (standalone report for sharing) |
| `ggml-large-v3-turbo-paseo-q8_0.bin` | 834 MB | Point `PASEO_WHISPER_MODEL` to this file (default: `C:\Users\brian\vision-test\models\whisper\`) |
| `speaker-models.zip` | ~125 MB | Extract `.onnx` files (`wespeaker_en_voxceleb_CAM++_LM.onnx`, `nemo_en_titanet_large.onnx`) into `./models/speaker/` |
| `qwen3-1.7b-lora.tar.gz.part00` + `.part01` | ~3.1 GB total | Reassemble & extract to WSL `/home/<user>/models/distill/qwen3-1.7b-lora` (default turn gate) |
| `qwen3-0.6b-lora.tar.gz` *(optional)* | ~1.1 GB | Ultra-light 70/73 turn gate (`0.38 s` wakeup, `1.5 GB` VRAM) |
| `nemotron-paseo-lora.tar.gz` *(optional)* | ~40 MB | 8B Nemotron NVFP4 teacher LoRA adapter (`71/73`, requires `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` + SGLang) |

### Quick Setup After Cloning

1. **Install Node dependencies** (for CPU speaker verification):
   ```powershell
   npm install
   ```

2. **Download Release assets** via GitHub CLI (`gh`):
   ```powershell
   gh release download v1.0.0 -D .\release-assets
   ```

3. **Install Stage 1 Speaker Models** (`0 VRAM`, runs on any CPU):
   ```powershell
   Expand-Archive .\release-assets\speaker-models.zip -DestinationPath .\models\speaker -Force
   ```

4. **Install Stage 2 Custom Whisper Model** (works with `whisper.cpp` / `whisper-server.exe` on CPU, Apple Silicon, or CUDA):
   ```powershell
   $env:PASEO_WHISPER_MODEL = (Resolve-Path .\release-assets\ggml-large-v3-turbo-paseo-q8_0.bin)
   ```

5. **Reassemble & Extract Stage 3 Distilled `Qwen3-1.7B` Turn Gate** (in Ubuntu WSL2 / Linux):
   ```bash
   mkdir -p ~/models/distill
   cat release-assets/qwen3-1.7b-lora.tar.gz.part* | tar -xzf - -C ~/models/distill
   ```
   Then launch the auto-unloading gate server (requires Docker + NVIDIA Container Toolkit):
   ```powershell
   .\tuning\distill\local_qwen_gate.ps1 start
   ```

6. **Run the proxy server**:
   ```powershell
   node .\server.mjs
   ```
   Check health at `http://127.0.0.1:8093/health`.

---

## Reusability Note

- **Stage 1 (Speaker Verification):** 100% generic — swap in any user's 3 enrollment clips (`POST /v1/speaker/enroll`).
- **Stage 2 (Custom Whisper):** General English improved (`2.27%` LibriSpeech WER) and works across unseen voices, with domain vocabulary tuned for software engineering / AI workflows.
- **Stage 3 (Distilled `Qwen3-1.7B`):** Specialized 3-class turn-gating classifier — while the weights are specific to coding-assistant turn detection, the training/distillation scripts in `tuning/` are completely reusable for any custom classification task.

## Licenses & Attribution

All base models and distributed Release assets use permissive open licenses (MIT, Apache 2.0, OpenMDW-1.1). See [`LICENSES.md`](LICENSES.md) for full notices and attribution.
