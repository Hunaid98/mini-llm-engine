"""Phase 2 test: the sampler on hand-made logits where the right answer is known.
No model needed. Run:
    uv run python bench/check_sampler.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np

from engine.sampler import SamplingParams, apply_top_k, apply_top_p, sample

N = 20_000          # draws for statistical checks
failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


def freqs(logits, params, seed=0):
    """Sample N times (as a batch of N identical rows) -> frequency of each token."""
    rows = mx.broadcast_to(mx.array(logits, dtype=mx.float32)[None], (N, len(logits)))
    ids = np.array(sample(rows, params, key=mx.random.key(seed)))
    return np.bincount(ids, minlength=len(logits)) / N


# probabilities 0.4, 0.3, 0.2, 0.1  ->  logits = log(probs)
probs = np.array([0.4, 0.3, 0.2, 0.1])
logits = np.log(probs)

# 1. greedy
ids = np.array(sample(mx.array([[1.0, 5.0, 3.0], [9.0, 0.0, 2.0]]), SamplingParams(temperature=0)))
check("greedy picks argmax per row", ids.tolist() == [1, 0], str(ids.tolist()))

# 2. plain sampling reproduces the distribution
f = freqs(logits, SamplingParams(temperature=1.0))
check("T=1 matches probs", np.abs(f - probs).max() < 0.015, f"freqs={np.round(f, 3)}")

# 3. temperature: low T sharpens, high T flattens
f_low = freqs(logits, SamplingParams(temperature=0.3))
f_high = freqs(logits, SamplingParams(temperature=3.0))
expected_low = probs ** (1 / 0.3) / (probs ** (1 / 0.3)).sum()     # softmax(log p / T)
check("T=0.3 sharpens to expected", np.abs(f_low - expected_low).max() < 0.015,
      f"freqs={np.round(f_low, 3)} expected={np.round(expected_low, 3)}")
check("T=3.0 flattens", f_high.max() < 0.32 and f_high.min() > 0.18, f"freqs={np.round(f_high, 3)}")

# 4. top-k
filtered = np.array(apply_top_k(mx.array(logits[None]), 2))[0]
check("top_k=2 keeps exactly the 2 best", np.isfinite(filtered).tolist() == [True, True, False, False])
f = freqs(logits, SamplingParams(top_k=2))
check("top_k=2 renormalises to 4/7, 3/7", np.abs(f - [4/7, 3/7, 0, 0]).max() < 0.015, f"freqs={np.round(f, 3)}")
rand = mx.random.normal((50, 1000), key=mx.random.key(7))
ids = np.array(sample(rand, SamplingParams(top_k=1, temperature=1.5), key=mx.random.key(1)))
check("top_k=1 == greedy (50 random rows)", (ids == np.array(mx.argmax(rand, -1))).all())

# 5. top-p
for p, expect_kept in [(0.3, [1, 0, 0, 0]),   # 0.4 alone already >= 0.3
                       (0.5, [1, 1, 0, 0]),   # 0.4 < 0.5 -> need 0.3 too
                       (0.75, [1, 1, 1, 0]),  # 0.7 < 0.75 -> need 0.2 too
                       (1.0, [1, 1, 1, 1])]:
    kept = np.isfinite(np.array(apply_top_p(mx.array(logits[None]), p))[0]).astype(int).tolist()
    check(f"top_p={p} keeps {expect_kept}", kept == expect_kept, f"got {kept}")

# top-p must work when the vocab order is shuffled (tests the scatter-back step)
perm = np.random.default_rng(0).permutation(4)
kept = np.isfinite(np.array(apply_top_p(mx.array(logits[perm][None]), 0.5))[0])
check("top_p works on shuffled order", set(perm[kept].tolist()) == {0, 1}, f"kept ids {perm[kept].tolist()}")

f = freqs(logits, SamplingParams(top_p=0.5))
check("top_p=0.5 renormalises to 4/7, 3/7", np.abs(f - [4/7, 3/7, 0, 0]).max() < 0.015, f"freqs={np.round(f, 3)}")

# 6. batch: each row filtered independently
batch = mx.array(np.log([[0.9, 0.05, 0.03, 0.02], [0.25, 0.25, 0.25, 0.25]]))
kept = np.isfinite(np.array(apply_top_p(batch, 0.8))).sum(-1).tolist()
check("top_p is per-row (confident row keeps 1, flat row keeps 4)", kept == [1, 4], f"kept per row {kept}")

# 7. realistic size: bf16 logits over the full Llama vocab
big = (mx.random.normal((4, 128256)) * 3).astype(mx.bfloat16)
ids = np.array(sample(big, SamplingParams(temperature=0.7, top_k=50, top_p=0.9), key=mx.random.key(2)))
top50 = np.argsort(-np.array(big.astype(mx.float32)), -1)[:, :50]
check("full vocab bf16: every sample is inside the top-50", all(ids[r] in top50[r] for r in range(4)),
      f"ids={ids.tolist()}")

# 8. seed -> reproducible
a = np.array(sample(big, SamplingParams(), key=mx.random.key(42)))
b = np.array(sample(big, SamplingParams(), key=mx.random.key(42)))
check("same key -> same tokens", (a == b).all())

print(f"\n{'ALL PASSED' if failures == 0 else f'{failures} FAILED'}")
sys.exit(1 if failures else 0)
