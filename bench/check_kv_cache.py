"""Phase 3 test: the KV cache must not change the model's answers.

Runs the same token sequence three ways and compares logits at every position:
  A. no cache: whole sequence in one forward pass (Phase 1 behaviour)
  B. prefill + decode: prompt at once, then 1 token per step through the cache
  C. chunked prefill: everything fed in chunks of 10 (tests the mask with offset > 0)

Strict check in float32 (B, C must equal A up to float rounding), then a
noise-level check in bf16 (Phase 1 lesson: bf16 is never bit-identical).
Run:  uv run python bench/check_kv_cache.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np
from mlx.utils import tree_map

from engine.kv_cache import KVCache, make_cache
from engine.loader import load_model

failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


# ---- 1. the cache data structure on its own --------------------------------
c = KVCache()
rng = np.random.default_rng(0)
chunks = [300, 1, 1, 250, 1, 5]            # crosses the 256 and 512 growth boundaries
all_k = []
for n in chunks:
    k = mx.array(rng.standard_normal((1, 8, n, 64)).astype(np.float32))
    ks, vs = c.update(k, k * 2)
    all_k.append(np.array(k))
expect = np.concatenate(all_k, axis=2)
check("cache returns exactly what was stored, across growth",
      np.array_equal(np.array(ks), expect) and np.array_equal(np.array(vs), expect * 2),
      f"offset={c.offset}, capacity={c.keys.shape[2]}, returned {ks.shape}")
check("capacity grows in 256-token chunks", c.keys.shape[2] == 768, f"capacity={c.keys.shape[2]}")

# ---- 2. the model with and without cache ------------------------------------
model, tok = load_model()
prompt = np.load("bench/reference/tokens.npy").tolist()                                   # 46 tokens
cont = tok.encode(" A KV cache stores the keys and values of earlier tokens so they are not recomputed.",
                  add_special_tokens=False)
seq = prompt + cont
P, N = len(prompt), len(seq)
n_layers = model.args.num_hidden_layers


def run_all(model):
    a = model(mx.array(seq)[None])[0]                          # A: (N, vocab)

    cache = make_cache(n_layers)                               # B: prefill + decode
    rows = [model(mx.array(prompt)[None], cache)[0]]
    for t in cont:
        rows.append(model(mx.array([[t]]), cache)[0])
    b = mx.concatenate(rows, axis=0)
    assert cache[0].offset == N

    cache = make_cache(n_layers)                               # C: chunks of 10
    c = mx.concatenate([model(mx.array(seq[i:i + 10])[None], cache)[0] for i in range(0, N, 10)], axis=0)

    last = model(mx.array(seq)[None], last_only=True)[0, -1]   # last_only must equal the last row
    return [np.array(x.astype(mx.float32)) for x in (a, b, c, last)]


def report(tag, a, b, c, last, tol, near_tie_ok):
    for name, x in [("prefill+decode", b), ("chunked prefill", c)]:
        d = np.abs(x - a)
        agree = x.argmax(-1) == a.argmax(-1)
        if near_tie_ok:
            # bf16 drift between the cached and uncached paths is up to ~0.75 per
            # logit (both top candidates can move together by ~0.4: seen at pos 24,
            # 'This' 13.625 vs 'The' 13.312 -> tied after chunked prefill). So a
            # flip is only a real problem when the reference margin is > 0.5.
            # The fp32 run below is the strict test (diff ~1e-4, no flips allowed).
            top2 = np.sort(a, -1)[:, -2:]
            margin = top2[:, 1] - top2[:, 0]
            for p in np.where(~agree)[0]:
                print(f"      pos {p}: argmax flip, reference margin {margin[p]:.3f}")
            agree |= margin < 0.5
        check(f"[{tag}] {name} == no cache", d.max() < tol and agree.all(),
              f"max diff {d.max():.2e}, mean {d.mean():.2e}, argmax {(x.argmax(-1) == a.argmax(-1)).sum()}/{N}")
    check(f"[{tag}] last_only == last row", np.abs(last - a[-1]).max() < tol, f"max diff {np.abs(last - a[-1]).max():.2e}")


print(f"\nsequence: {P} prompt + {N - P} continuation tokens")
report("bf16", *run_all(model), tol=1.5, near_tie_ok=True)

model.update(tree_map(lambda w: w.astype(mx.float32), model.parameters()))   # same model, now float32
report("fp32", *run_all(model), tol=1e-3, near_tie_ok=False)

print(f"\n{'ALL PASSED' if failures == 0 else f'{failures} FAILED'}")
sys.exit(1 if failures else 0)
