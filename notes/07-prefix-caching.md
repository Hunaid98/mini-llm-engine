# Phase 7: Prefix caching

**Goal:** never compute the same prompt prefix twice. Requests that start the same way
(a system prompt, a long document, the earlier turns of a chat) share KV blocks.
**Status:** ✅ done. With a shared 1,000-token system prompt: **4.7× throughput, 8× faster first
token, 92% of prompt tokens reused**, with outputs identical to running alone.

| File | What it does |
|---|---|
| `engine/kv_cache.py` | `block_hashes()`, `PrefixCachingAllocator` (ref counts, hash table, LRU eviction) |
| `engine/scheduler.py` | `on_admit` (look up the prefix), `on_admit_failed`, `on_tokens_cached` (register full blocks) |
| `engine/engine.py` | `LLMEngine(prefix_caching=True)` is the default |
| `bench/check_prefix_cache.py` | Allocator unit tests + engine outputs identical while the cache hits |
| `bench/benchmark_prefix.py` | On vs off with a shared system prompt |

---

## 1. Why it matters

Real traffic repeats itself constantly:

- **System prompts:** every request to a product has the same instructions in front, often
  thousands of tokens (tool definitions, policies, examples).
- **Multi-turn chat:** turn 5 resends turns 1–4 in full.
- **Documents:** many questions about the same PDF.

Without prefix caching, every request prefills all of that again. Prefill is the expensive,
compute-bound part (Phase 3), and it decides the time to first token. This is why API providers
charge less for "cached input tokens".

## 2. The idea: blocks you can look up

Phase 6 already split every request's K/V into 16-token blocks. Now each **full** block gets a name:

```
h0 = hash(None, tokens[0:16])
h1 = hash(h0,   tokens[16:32])
h2 = hash(h1,   tokens[32:48])  ...
```

The hash is **chained**: it covers the block's tokens *and everything before it*. That matters
because a token's K/V depend on all earlier tokens (attention). The same 16 words after a different
history have different K/V, so they must get a different hash. Tested: changing only the first token
changes every later hash.

A table `hash → block id` makes cached blocks findable.

```
request A (finished):  [h0][h1][h2][h3][h4] [partial]
request B arrives:      h0  h1  h2  h3  ≠    → reuse 4 blocks (64 tokens), compute from token 64 on
```

Because the hashes are chained, the first miss ends the search: no later block can match.

## 3. Reference counts and the life of a block

```
                 allocate()                    lookup() hit (another request)
   FREE, EMPTY ─────────────► IN USE (ref=1) ◄────────────────────────────┐
        ▲                         │  free() → ref−1                        │
        │ evict (LRU,             ▼  ref reaches 0                         │
        │ only if memory      FREE, CACHED (ref=0, still findable) ────────┘
        │ is needed)              │                          lookup() hit revives it
        └─────────────────────────┘
```

- **ref_count:** how many requests currently point at the block. A shared system prompt block
  might have ref_count 32.
- When a request finishes, its blocks go to ref 0 but **stay cached**. The next request with
  the same prefix revives them for free.
- **Eviction** only happens when someone needs a block and no empty one is left. Then the
  **least recently used** cached block is overwritten and its hash forgotten.
- Empty blocks are always handed out before cached ones, so the cache is never evicted needlessly.
- Cached-but-free blocks **count as free memory**. Prefix caching never blocks admission: the
  cache uses leftover space only.

## 4. The safety rules

1. **Only full blocks are shared.** A request's last, partially filled block is private. Shared
   blocks are never written to again, because a request only writes K/V for positions ≥ `num_cached`,
   and every shared block lies before that.
2. **At most `len(prompt) − 1` tokens are reused.** The last prompt token must go through the
   model, because its logits produce the first output token. (When a whole prompt is cached, its
   last block is recomputed.)
3. **Only computed blocks are registered.** `on_tokens_cached` runs after a step's forward pass,
   so a block becomes findable only once its K/V really exist.

## 5. Where it plugs in

```python
on_admit(r):          # before admission
    for h in r's block hashes:
        b = allocator.lookup(h)          # hit: ref+1
        if b is None: break
        r.block_table.append(b)
    r.num_cached = matched_blocks * 16   # these tokens are simply skipped

on_admit_failed(r):   # not enough memory after all → give the shared blocks back

on_tokens_cached(r):  # after each step
    register every block of r that just became full (prompt AND generated tokens)
```

Thanks to Phase 6's request model ("feed `all_tokens[num_cached:]`"), setting `num_cached` is all it
takes to skip the cached part. Registering **generated** blocks too is what makes multi-turn chat hit:
turn 2's prompt contains turn 1's answer.

A nice side effect: a **preempted** request (Phase 6) usually finds its own blocks still cached when
it resumes, so recomputing it is nearly free.

## 6. Correctness (`bench/check_prefix_cache.py`, float32, strict)

```
PASS  chained hash: a different first block changes EVERY later hash
PASS  lookup hit adds a reference / freed blocks stay cached / empty blocks first / revive / LRU eviction
PASS  shared system prompt: all 6 outputs == alone
PASS  later requests reused the system prompt       prompt ~104 tok, reused per request: [80, 80, 80, 80, 80]
PASS  identical request: reused all full blocks     96 of 104 tokens
PASS  multi-turn: turn 2 reused turn 1's prompt and part of its generated answer   reused 112 (identical prefix 112)
PASS  tiny pool: all 6 outputs == alone             evictions=6
PASS  every block free again (ref count 0 everywhere)
```

- **80 of 104:** the system prompt plus the chat template header. The rest differs (the question).
- **Multi-turn 112 = the identical prefix exactly.** Turn 2 reused turn 1's prompt *and* the start
  of the generated answer. The answer ends with `<|eot_id|>` (not stored) and is re-tokenized as text,
  so the identical part ends there.

## 7. Results (`bench/benchmark_prefix.py`)

32 requests, each = the same 1,000-token system prompt + 50 unique tokens, 64 output tokens:

```
prefix cache  wall s   tok/s  TTFT avg  TTFT p95  prompt tok computed  reused
off             32.9    62.3    15.31s    28.35s               33,600      0%
ON               7.0   292.4     1.89s     2.55s                2,848     92%
```

- **33,600 → 2,848 prompt tokens computed.** That's exactly 1,050 for the first request plus
  31 × (50 unique + 8), because the shared prefix ends partway through a block.
- **TTFT 15.3 s → 1.9 s**, and throughput 4.7×: prefill was most of the work, and most of it is gone.
- **Memory:** the system prompt's 63 blocks are stored **once** with ref_count 32, instead of 32 copies.

## Next: Phase 8, the server

The engine is complete. Next, put it behind an HTTP API that any OpenAI client can talk to,
with streaming.
