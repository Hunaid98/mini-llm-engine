"""Phase 5 test: batching must not change any sequence's answer.

Four sequences step through the model TOGETHER with a messy schedule - different
prompt lengths, chunked prefill, decode, sequences joining late and leaving early,
prefill and decode mixed in one step. Each sequence's logits must equal running
that sequence ALONE with the same chunks (single-sequence path from Phase 3).

Strict in float32, noise-level in bf16. Run:  uv run python bench/check_batch.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np
from mlx.utils import tree_map

from engine.kv_cache import make_cache
from engine.loader import load_model

failures = 0
rng = np.random.default_rng(0)

# Per step: which sequences take part and how many new tokens each feeds.
#            A: prompt 40        B: prompt 25 in chunks   C: joins at step 2   D: short, leaves early
SCHEDULE = [
    {"A": 40, "B": 10, "D": 5},          # A full prefill, B first chunk, D prefill
    {"A": 1, "B": 10, "D": 1},           # A decodes while B still prefilling (mixed step)
    {"A": 1, "B": 5, "C": 30, "D": 1},   # B last chunk, C joins with a whole prompt
    {"A": 1, "B": 1, "C": 1},            # D has left
    {"A": 1, "B": 1, "C": 1},
    {"B": 1, "C": 1},                    # A has left
]
seqs = sorted({s for step in SCHEDULE for s in step})
total = {s: sum(step.get(s, 0) for step in SCHEDULE) for s in seqs}
tokens = {s: rng.integers(1000, 100_000, total[s]).tolist() for s in seqs}


def run_batched(model):
    caches = {s: make_cache(model.args.num_hidden_layers) for s in seqs}
    pos = {s: 0 for s in seqs}
    out = {s: [] for s in seqs}
    for step in SCHEDULE:
        names = list(step)
        chunks = [tokens[s][pos[s]: pos[s] + step[s]] for s in names]
        logits = model.forward_batch(chunks, [caches[s] for s in names])     # (N, vocab)
        for i, s in enumerate(names):
            out[s].append(np.array(logits[i].astype(mx.float32)))
            pos[s] += step[s]
    return out


def run_alone(model):
    out = {s: [] for s in seqs}
    for s in seqs:
        cache = make_cache(model.args.num_hidden_layers)
        pos = 0
        for step in SCHEDULE:
            if s in step:
                chunk = tokens[s][pos: pos + step[s]]
                logits = model(mx.array(chunk)[None], cache, last_only=True)[0, -1]
                out[s].append(np.array(logits.astype(mx.float32)))
                pos += step[s]
    return out


def compare(tag, model, tol, near_tie):
    global failures
    b, a = run_batched(model), run_alone(model)
    for s in seqs:
        B, A = np.stack(b[s]), np.stack(a[s])
        d = np.abs(B - A).max()
        agree = B.argmax(-1) == A.argmax(-1)
        if near_tie:
            top2 = np.sort(A, -1)[:, -2:]
            agree |= (top2[:, 1] - top2[:, 0]) < 0.5      # same bf16 rule as check_kv_cache.py
        ok = d < tol and agree.all()
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'}  [{tag}] seq {s} ({len(b[s])} steps, {total[s]} tokens): "
              f"batched vs alone max diff {d:.2e}, argmax {(B.argmax(-1) == A.argmax(-1)).sum()}/{len(B)}")


for fast in (True, False):
    model, _ = load_model(fast=fast)
    name = "fused" if fast else "hand-written"
    compare(f"bf16 {name}", model, tol=1.5, near_tie=True)
    model.update(tree_map(lambda w: w.astype(mx.float32), model.parameters()))
    compare(f"fp32 {name}", model, tol=1e-3, near_tie=False)
    del model
    mx.clear_cache()

print(f"\n{'ALL PASSED' if failures == 0 else f'{failures} FAILED'}")
sys.exit(1 if failures else 0)
