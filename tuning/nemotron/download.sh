#!/usr/bin/env bash
# Downloads nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 from huggingface.co into WSL (resumable).
set -euo pipefail
REPO="nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"
D="$HOME/models/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"
mkdir -p "$D"
cd "$D"
for f in .gitattributes LICENSE NOTICE README.md chat_template.jinja config.json decision.json \
         decision_template.jinja special_tokens_map.json tokenizer.json tokenizer_config.json model.safetensors; do
  curl -fL --retry 5 -C - -sS -o "$f" "https://huggingface.co/$REPO/resolve/main/$f"
  echo "got $f"
done
ls -l "$D"
sha256sum model.safetensors
