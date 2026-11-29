"""Phase 6 test: the paged KV cache gives the same logits as running each sequence alone.

Same messy schedule as check_batch.py (chunked prefill, mixed prefill+decode, late join,
early leave), but K/V live in a shared block pool. The allocator's free list is SHUFFLED
so every sequence's blocks are scattered across the pool, and block_size 4 is tested too
so sequences cross many block boundaries. Finished sequences return their blocks and a
late sequence reuses them.
Run:  uv run python bench/check_paged.py
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np
from mlx.utils import tree_map

from engine.kv_cache import BlockAllocator, PagedKVCache, build_paged_metadata, make_cache
from engine.loader import load_model

failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


# ---- allocator + metadata, no model ----------------------------------------
a = BlockAllocator(4)
got = [a.allocate() for _ in range(4)]
try:
    a.allocate()
    full_raised = False
except MemoryError:
    full_raised = True
a.free(got[:2])
check("allocator: hands out each block once, raises when full, reuses freed",
      sorted(got) == [0, 1, 2, 3] and full_raised and a.num_free == 2)

m = build_paged_metadata([3, 1], [0, 5], [[7, 2], [4, 9]], block_size=4)
#   seq 0: positions 0,1,2 -> block 7 -> slots 28,29,30
#   seq 1: position 5      -> block_table[1]=9, offset 1 -> slot 37; history slots 16..19, 36, 37
check("metadata: slot mapping follows the block table", m.slot_mapping.tolist() == [28, 29, 30, 37],
      str(m.slot_mapping.tolist()))
check("metadata: decode reads its blocks, padding masked",
      m.dec_blocks.tolist() == [[4, 9]] and (m.dec_mask[0, 0, 0] == 0).tolist() == [True] * 6 + [False] * 2,
      f"blocks {m.dec_blocks.tolist()}")
check("metadata: positions per token", m.positions.tolist() == [0, 1, 2, 5])

# ---- model: paged vs alone -------------------------------------------------
rng = np.random.default_rng(0)
SCHEDULE = [
    {"A": 40, "B": 10, "D": 5},
    {"A": 1, "B": 10, "D": 1},
    {"A": 1, "B": 5, "D": 1},
    {"A": 1, "B": 1},                    # D leaves -> frees blocks
    {"A": 1, "B": 1, "C": 30},           # C joins late, reuses D's blocks
    {"B": 1, "C": 1},                    # A leaves
    {"B": 1, "C": 1},
]
seqs = sorted({s for st in SCHEDULE for s in st})
total = {s: sum(st.get(s, 0) for st in SCHEDULE) for s in seqs}
tokens = {s: rng.integers(1000, 100_000, total[s]).tolist() for s in seqs}
last_step = {s: max(i for i, st in enumerate(SCHEDULE) if s in st) for s in seqs}
# Pool = exactly the peak demand (A + B + C alive together), so C can only start
# by reusing the blocks D returned. A=44, B=28, C=32 tokens:
#   block_size 16 -> 3+2+2 = 7 blocks,  block_size 4 -> 11+7+8 = 26 blocks
POOL = {16: 7, 4: 26}


def run_paged(model, block_size):
    args = model.args
    cache = PagedKVCache(args.num_hidden_layers, args.num_key_value_heads, args.head_dim,
                         num_blocks=POOL[block_size], block_size=block_size, dtype=model.model.norm.weight.dtype)
    ids = list(cache.allocator.free_ids)
    random.Random(0).shuffle(ids)                      # scatter blocks across the pool
    cache.allocator.free_ids.clear()
    cache.allocator.free_ids.extend(ids)
    tables = {s: [] for s in seqs}
    cached = {s: 0 for s in seqs}
    out = {s: [] for s in seqs}
    reused = False
    freed = set()
    for i, st in enumerate(SCHEDULE):
        names = list(st)
        for s in names:
            for _ in range(cache.blocks_needed(cached[s], st[s], len(tables[s]))):
                b = cache.allocator.allocate()
                reused |= b in freed
                tables[s].append(b)
        chunks = [tokens[s][cached[s]: cached[s] + st[s]] for s in names]
        logits = model.forward_paged(chunks, [cached[s] for s in names], [tables[s] for s in names], cache)
        for j, s in enumerate(names):
            out[s].append(np.array(logits[j].astype(mx.float32)))
            cached[s] += st[s]
            if i == last_step[s]:                       # finished -> return blocks
                freed |= set(tables[s])
                cache.allocator.free(tables[s])
                tables[s] = []
    return out, reused


def run_alone(model):
    out = {s: [] for s in seqs}
    for s in seqs:
        c = make_cache(model.args.num_hidden_layers)
        pos = 0
        for st in SCHEDULE:
            if s in st:
                lg = model(mx.array(tokens[s][pos: pos + st[s]])[None], c, last_only=True)[0, -1]
                out[s].append(np.array(lg.astype(mx.float32)))
                pos += st[s]
    return out


def compare(tag, model, tol, near_tie):
    alone = run_alone(model)
    for bs in (16, 4):
        paged, reused = run_paged(model, bs)
        worst, flips_ok, flips = 0.0, True, 0
        for s in seqs:
            P, A = np.stack(paged[s]), np.stack(alone[s])
            worst = max(worst, np.abs(P - A).max())
            agree = P.argmax(-1) == A.argmax(-1)
            flips += (~agree).sum()
            if near_tie:
                top2 = np.sort(A, -1)[:, -2:]
                agree |= (top2[:, 1] - top2[:, 0]) < 0.5
            flips_ok &= agree.all()
        check(f"[{tag}] block_size {bs:2d}: paged == alone (blocks scattered, freed blocks reused={reused})",
              worst < tol and flips_ok and reused, f"max diff {worst:.2e}, argmax flips {flips}")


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
