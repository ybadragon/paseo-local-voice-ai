# Licenses & Model Attributions

This repository's scripts, proxy server, benchmarks, and engineering report are provided under the **MIT License**.

The pretrained base models, adapters, and distilled checkpoints distributed via GitHub Releases inherit their respective upstream open licenses:

| Component / Release Asset | Upstream Base Model / Source | License |
| --- | --- | --- |
| `ggml-large-v3-turbo-paseo-q8_0.bin` | `openai/whisper-large-v3-turbo` (OpenAI) + `whisper.cpp` GGML tooling | **MIT License** |
| `qwen3-1.7b-lora` & `qwen3-0.6b-lora` | `Qwen/Qwen3-1.7B` & `Qwen/Qwen3-0.6B` (Alibaba Cloud / Qwen) | **Apache License 2.0** |
| `nemotron-paseo-lora` (adapter) & teacher outputs | `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` (NVIDIA) | **OpenMDW-1.1** *(permits unrestricted use, modification, and sharing of outputs and derivatives)* |
| `wespeaker_en_voxceleb_CAM++_LM.onnx` | WeSpeaker / `k2-fsa/sherpa-onnx` | **Apache License 2.0** |
| `nemo_en_titanet_large.onnx` | NVIDIA NeMo `TitaNet-Large` / `k2-fsa/sherpa-onnx` | **Apache License 2.0** |
| Synthetic & Real Audio Training Data *(not redistributed)* | Kokoro-82M (**Apache 2.0**), LibriSpeech `test.clean` (**CC BY 4.0**) | Upstream open licenses |

All trademarks and model names belong to their respective owners.
