"""Day 1 baseline: runs the model with mlx-lm (the reference engine).

1. Prints a reply and tokens/sec -> the speed your engine will be compared to.
2. Saves the reference logits for a fixed prompt -> phase 1 is done when your
   own model.py produces the same logits.
"""
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import generate, load

MODEL_PATH = sys.argv[1] if len(sys.argv) > 1 else "models/Llama-3.2-1B-Instruct"
PROMPT = "Explain what a KV cache is in two sentences."

model, tokenizer = load(MODEL_PATH)

messages = [{"role": "user", "content": PROMPT}]
prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)

print("==> Generation (verbose shows tokens/sec)\n")
generate(model, tokenizer, prompt=prompt, max_tokens=200, verbose=True)

print("\n==> Saving reference logits")
tokens = prompt if isinstance(prompt, list) else tokenizer.encode(prompt)
logits = model(mx.array(tokens)[None])          # shape: (1, seq_len, vocab_size)
out = Path("bench/reference")
out.mkdir(exist_ok=True)
np.save(out / "tokens.npy", np.array(tokens))
np.save(out / "logits.npy", np.array(logits.astype(mx.float32)))
print(f"Saved {len(tokens)} prompt tokens and logits {logits.shape} to {out}/")
