"""Phase 1 test: does engine/model.py produce the same logits as mlx-lm?

Checks BOTH code paths of the model:
  hand-written (fast=False) - the readable reference ops from Phase 1
  fused        (fast=True)  - mx.fast kernels, what the engine serves with (Phase 4)

Reference logits come from bench/baseline.py. Run:
    uv run python bench/check_logits.py
"""
import gc
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from engine.loader import load_model

MODEL_PATH = sys.argv[1] if len(sys.argv) > 1 else "models/Llama-3.2-1B-Instruct"

tokens = np.load("bench/reference/tokens.npy")
ref = np.load("bench/reference/logits.npy")[0]                 # (L, vocab)
ref_top2 = np.sort(ref, axis=-1)[:, -2:]
# bf16 has ~3 significant digits: two bf16 implementations of the same math
# can differ by ~1.0 on logits around 25-40 (mlx-lm bf16 vs its own float32
# run differs by 1.29). In float32 ours and mlx-lm agree to ~0.0002.
# So: an argmax disagreement is only acceptable where the reference's top-2
# are within bf16 noise of each other (a near-tie).
near_tie = (ref_top2[:, 1] - ref_top2[:, 0]) < 0.25


def check(fast: bool) -> bool:
    name = "fused (fast=True)" if fast else "hand-written (fast=False)"
    print(f"=== {name} ===")
    model, tokenizer = load_model(MODEL_PATH, fast=fast)
    n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(f"Loaded model: {n_params / 1e9:.3f}B parameters")

    start = time.perf_counter()
    ours = model(mx.array(tokens)[None])
    mx.eval(ours)
    print(f"Forward pass on {len(tokens)} tokens: {(time.perf_counter() - start) * 1000:.0f} ms")
    ours = np.array(ours.astype(mx.float32))[0]

    diff = np.abs(ours - ref)
    argmax_match = ours.argmax(-1) == ref.argmax(-1)
    top5_ours = set(np.argsort(ours[-1])[-5:])
    top5_ref = set(np.argsort(ref[-1])[-5:])
    print(f"max abs diff:           {diff.max():.4f}")
    print(f"mean abs diff:          {diff.mean():.4f}")
    print(f"argmax match:           {argmax_match.sum()}/{len(argmax_match)} positions")
    print(f"last-token top-5 overlap: {len(top5_ours & top5_ref)}/5")
    print(f"next token (ours / ref): {tokenizer.decode([ours[-1].argmax()])!r} / "
          f"{tokenizer.decode([ref[-1].argmax()])!r}")
    for p in np.where(~argmax_match)[0]:
        print(f"  pos {p}: argmax differs, ref top-2 margin "
              f"{ref_top2[p, 1] - ref_top2[p, 0]:.3f} -> {'near-tie, OK' if near_tie[p] else 'REAL MISMATCH'}")

    ok = (argmax_match | near_tie).all() and diff.max() < 1.5 and diff.mean() < 0.1
    print(f"{'PASS' if ok else 'FAIL'}: {name}\n")
    del model                                     # free 2.5 GB before loading the next copy
    gc.collect()
    mx.clear_cache()
    return ok


results = [check(fast=False), check(fast=True)]
print("PASS: model.py matches the reference (both paths)" if all(results) else "FAIL: logits differ")
sys.exit(0 if all(results) else 1)
