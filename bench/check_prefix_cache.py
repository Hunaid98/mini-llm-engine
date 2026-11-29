"""Phase 7 test: prefix caching reuses blocks without changing any output.

1. Allocator: reference counts, hash lookup, revive from the free queue,
   LRU eviction, empty blocks handed out before cached ones.
2. Engine (float32, strict): outputs must be IDENTICAL to running alone, while
   the cache really hits:
     - 6 requests sharing a long system prompt
     - the same request sent twice (second one reuses everything but the last block)
     - a multi-turn chat: turn 2 reuses turn 1's prompt AND the generated answer
     - a tiny pool, so cached blocks must be evicted (LRU) to make room
   Afterwards every block must be back in the free queue (ref count 0).
Run:  uv run python bench/check_prefix_cache.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
from mlx.utils import tree_map

from engine.engine import LLMEngine
from engine.kv_cache import PagedKVCache, PrefixCachingAllocator, block_hashes
from engine.sampler import SamplingParams

failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


# ---- 1. allocator ----------------------------------------------------------
a = PrefixCachingAllocator(4)
h = block_hashes(list(range(32)), 16)                       # 2 full blocks -> 2 chained hashes
h_other = block_hashes([99] + list(range(1, 32)), 16)       # first token differs
check("chained hash: a different first block changes EVERY later hash",
      h[0] != h_other[0] and h[1] != h_other[1] and h[1] == block_hashes(list(range(32)), 16)[1])
b0, b1 = a.allocate(), a.allocate()
a.register(b0, h[0]); a.register(b1, h[1])
check("lookup hit adds a reference", a.lookup(h[0]) == b0 and a.ref_count[b0] == 2)
a.free([b0, b0, b1])                                        # all refs gone -> free but still cached
check("freed blocks stay cached and count as free", a.num_free == 4 and h[0] in a.cached)
x = a.allocate()
check("empty blocks are handed out before cached ones", x not in (b0, b1))
check("a cached free block can be revived", a.lookup(h[1]) == b1 and a.num_free == 2)
y = a.allocate()                                            # only b0 (cached, free) and one empty left
z = a.allocate()
check("LRU eviction when nothing empty is left", {y, z} == {b0, ({0, 1, 2, 3} - {b0, b1, x}).pop()}
      and h[0] not in a.cached and a.evictions == 1, f"evictions={a.evictions}")

# ---- 2. engine ---------------------------------------------------------------
SYSTEM = ("You are a helpful assistant for a small bakery. You answer questions about opening hours, "
          "bread, cakes, prices and allergies. Opening hours: Monday to Friday 7am to 6pm, Saturday "
          "8am to 2pm, closed on Sunday. All bread is baked fresh every morning. Answer briefly.")
QUESTIONS = ["Are you open on Sunday?", "What time do you open on Saturday?", "Is the bread fresh?",
             "Do you sell cakes?", "When do you close on weekdays?", "Can I visit on Sunday morning?"]
chats = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}] for q in QUESTIONS]
P = SamplingParams(temperature=0, max_tokens=24)

eng = LLMEngine(paged=False)
eng.model.update(tree_map(lambda w: w.astype(mx.float32), eng.model.parameters()))
args = eng.model.args


def alone(prompt):
    return list(eng.generate_tokens(eng.encode_chat(prompt) if isinstance(prompt[0], dict) else prompt, P))


def use_pool(num_blocks):
    eng.kv_cache = PagedKVCache(args.num_hidden_layers, args.num_key_value_heads, args.head_dim,
                                num_blocks, 16, dtype=mx.float32, prefix_caching=True)
    eng.configure(max_num_seqs=8, max_num_batched_tokens=512)


def run(prompts, params=P):
    ids = [eng.add_request(p, params) for p in prompts]
    while eng.has_unfinished():
        eng.step()
    return [eng.requests.pop(i) for i in ids]


def all_free():
    al = eng.kv_cache.allocator
    return al.num_free == al.num_blocks and all(c == 0 for c in al.ref_count)


ref = [alone(c) for c in chats]
prompt_len = len(eng.encode_chat(chats[0]))

# 2a. shared system prompt: first request alone fills the cache, then 5 more
use_pool(256)
first = run(chats[:1])
rest = run(chats[1:])
reqs = first + rest
check("shared system prompt: all 6 outputs == alone", [r.output_ids for r in reqs] == ref)
hits = [r.num_prefix_hit for r in rest]
check("later requests reused the system prompt", min(hits) >= 64,
      f"prompt ~{prompt_len} tok, reused per request: {hits}")

# 2b. the identical request again: everything but the last (partial) block is reused
again = run(chats[:1])[0]
check("identical request: output == alone", again.output_ids == ref[0])
check("identical request: reused all full blocks of its prompt",
      again.num_prefix_hit == ((prompt_len - 1) // 16) * 16, f"{again.num_prefix_hit} of {prompt_len} tokens")

# 2c. multi-turn: turn 2 = turn 1 prompt + answer + new question
turn1 = run(chats[:1])[0]
history = chats[0] + [{"role": "assistant", "content": eng.tokenizer.decode(turn1.output_ids)},
                      {"role": "user", "content": "And on Saturday?"}]
turn2_ids = eng.encode_chat(history)
t1_ids = turn1.prompt_ids + turn1.output_ids
common = next(i for i, (x, y) in enumerate(zip(turn2_ids + [-1], t1_ids + [-2])) if x != y)
turn2 = run([turn2_ids])[0]
check("multi-turn: turn 2 output == alone", turn2.output_ids == alone(turn2_ids))
check("multi-turn: turn 2 reused turn 1's prompt and part of its generated answer",
      turn2.num_prefix_hit > prompt_len, f"reused {turn2.num_prefix_hit} tokens "
      f"(prompt {prompt_len}, identical prefix {common})")
check("all blocks free again after 2a-2c", all_free())

# 2d. tiny pool: eviction + preemption, outputs still identical
use_pool(12)
small = run(chats)
check("tiny pool: all 6 outputs == alone", [r.output_ids for r in small] == ref,
      f"evictions={eng.kv_cache.allocator.evictions}, preemptions={eng.scheduler.num_preemptions}, "
      f"hits={sum(r.num_prefix_hit for r in small)} tok")
check("tiny pool: cached blocks were evicted", eng.kv_cache.allocator.evictions > 0)
check("tiny pool: every block free again", all_free())

print(f"\n{'ALL PASSED' if failures == 0 else f'{failures} FAILED'}")
sys.exit(1 if failures else 0)
