#!/usr/bin/env bash
# Downloads Llama 3.2 1B Instruct (development model) into ./models
set -euo pipefail
MODEL="${1:-meta-llama/Llama-3.2-1B-Instruct}"
DEST="models/$(basename "$MODEL")"
echo "==> Downloading $MODEL to $DEST (about 2.5 GB)"
uv run hf download "$MODEL" \
  --include "*.json" "*.safetensors" "tokenizer*" \
  --local-dir "$DEST"
echo "==> Done: $DEST"
