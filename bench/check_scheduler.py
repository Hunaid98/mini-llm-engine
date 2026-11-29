"""Phase 5/6 test: the batched engine gives every request exactly what it would get alone.

Runs in three configurations:
  contiguous   Phase 5 per-request caches
  paged        Phase 6 block pool, plenty of memory
  paged-tiny   Phase 6 with only 7 blocks -> requests MUST be preempted and recomputed
Tight limits force every scheduler path: max 3 requests at once, 32-token budget
per step (chunked prefill), different output lengths. In float32, token ids must
be IDENTICAL to running each request alone (single-request Engine), for greedy and
seeded sampling - even for requests that were preempted.
Run:  uv run python bench/check_scheduler.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
from mlx.utils import tree_map

from engine.engine import LLMEngine
from engine.kv_cache import PagedKVCache
from engine.sampler import SamplingParams

failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


QUESTIONS = ["What is the capital of France?",
             "Name three primary colors.",
             "Explain gravity to a child in one sentence.",
             "Write a haiku about the sea.",
             "What is 12 times 12?"]
prompts = [[{"role": "user", "content": q}] for q in QUESTIONS]
greedy = [SamplingParams(temperature=0, max_tokens=n) for n in (12, 20, 8, 16, 10)]
sampled = [SamplingParams(temperature=0.9, top_p=0.9, top_k=50, seed=s, max_tokens=15) for s in range(5)]

eng = LLMEngine(paged=False)
eng.model.update(tree_map(lambda w: w.astype(mx.float32), eng.model.parameters()))   # strict mode
args = eng.model.args
alone = {}
for name, plist in (("greedy", greedy), ("sampled", sampled)):
    alone[name] = [list(eng.generate_tokens(eng.encode_chat(p), sp)) for p, sp in zip(prompts, plist)]

CONFIGS = {
    "contiguous": None,
    "paged": 256,
    "paged-tiny": 7,           # each request starts at 3 blocks, grows to 4: two fit, then one must be preempted
}
for cfg, num_blocks in CONFIGS.items():
    eng.kv_cache = (PagedKVCache(args.num_hidden_layers, args.num_key_value_heads, args.head_dim,
                                 num_blocks, 16, dtype=mx.float32) if num_blocks else None)
    eng.configure(max_num_seqs=3, max_num_batched_tokens=32)
    print(f"--- {cfg} ---")
    for name, plist in (("greedy", greedy), ("sampled", sampled)):
        ids = [eng.add_request(p, sp) for p, sp in zip(prompts, plist)]
        max_running = steps = chunked = 0
        while eng.has_unfinished():
            outs = eng.step()
            steps += 1
            max_running = max(max_running, len(outs))
            chunked += sum(o.new_token is None and not o.finished for o in outs)
        reqs = [eng.requests.pop(rid) for rid in ids]
        same = [r.output_ids == ref for r, ref in zip(reqs, alone[name])]
        pre = sum(r.num_preemptions for r in reqs)
        check(f"[{cfg}] {name}: all 5 outputs batched == alone", all(same),
              f"{sum(same)}/5 same | {steps} steps, max {max_running}/step, {chunked} prompt chunks, {pre} preemptions")
    if num_blocks:
        check(f"[{cfg}] every block returned to the pool",
              eng.kv_cache.allocator.num_free == num_blocks, f"{eng.kv_cache.allocator.num_free}/{num_blocks} free")
    if cfg == "paged-tiny":
        check(f"[{cfg}] preemption actually happened", eng.scheduler.num_preemptions > 0,
              f"{eng.scheduler.num_preemptions} preemptions")

print(f"\n{'ALL PASSED' if failures == 0 else f'{failures} FAILED'}")
sys.exit(1 if failures else 0)
