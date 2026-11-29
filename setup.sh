#!/usr/bin/env bash
# One-time setup for mini-llm-engine on Apple Silicon.
set -euo pipefail

echo "==> Checking machine"
if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "This project needs an Apple Silicon Mac (MLX uses the Metal GPU)." >&2
  exit 1
fi

echo "==> Checking uv (Python package manager)"
if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "==> Creating Python 3.12 environment and installing dependencies"
uv python install 3.12
uv sync

echo "==> Verifying MLX can use the GPU"
uv run python bench/verify_env.py

cat << 'MSG'

Setup done. Next steps:
  1. Request access: https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct
  2. Create a read token at https://huggingface.co/settings/tokens
  3. Log in:          uv run hf auth login
  4. Download model:  ./download_model.sh
  5. Run baseline:    uv run python bench/baseline.py
MSG
