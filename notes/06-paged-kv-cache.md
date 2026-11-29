# Phase 6: Paged KV cache (and our own PagedAttention kernel)

**Goal:** manage KV memory like an operating system manages RAM. Fixed-size blocks come from one
shared pool, memory is accounted exactly, and nothing is wasted.
**Status:** ✅ done. Admission by real free memory, preemption when memory runs out, and a
**custom Metal kernel** that reads K/V straight from the blocks. At 64 concurrent requests:
**306 tok/s, +45%** over Phase 5.

| File | What it does |
|---|---|
| `engine/kv_cache.py` | `BlockAllocator`, `PagedKVCache` (the pool), `build_paged_metadata()` |
| `engine/paged_attention.py` | **Our PagedAttention decode kernel**, written in Metal |
| `engine/model.py` | `forward_paged()`: flattened batch on the block pool; `apply_rope_positions()` |
| `engine/scheduler.py` | Rewritten: unified request model, admission by free blocks, preemption |
| `engine/engine.py` | `LLMEngine(paged=True, kv_cache_gb=2.0)` is the default |
| `bench/check_paged.py` | Paged == alone (scattered blocks, block reuse, block sizes 16 and 4) |
| `bench/check_scheduler.py` | Engine outputs identical to alone: contiguous, paged, and **under preemption** |

---

## 1. The problem with per-request caches

Phase 5 gave each request its own growing buffer (in 256-token chunks):

```
request A: [██████████░░░░░░░░░░░░]   reserved 256, using 100   → 156 slots wasted
request B: [████████████████████░░]   reserved 512, using 480
request C: [██░░░░░░░░░░░░░░░░░░░░]   reserved 256, using 20    → 236 slots wasted
```

- **Waste:** reserved but unused space (internal fragmentation). The vLLM paper measured
  60–80% of KV memory wasted this way in earlier systems.
- **No accounting:** the scheduler can't know how many more requests fit. `max_num_seqs` is a guess.
  Guess too high and you run out of memory; too low and the GPU sits half idle.
- **No sharing:** two requests with the same system prompt each store their own copy (Phase 7 fixes this).

## 2. The idea: pages, like virtual memory

```
                     ONE pool per layer, cut into blocks of 16 tokens
pool:     [ b0 ][ b1 ][ b2 ][ b3 ][ b4 ][ b5 ][ b6 ][ b7 ] ...
            A     C     A     B     B     -     A     -       (- = free)

block tables:   A → [0, 2, 6]      tokens 0-15 in b0, 16-31 in b2, 32-47 in b6
                B → [3, 4]
                C → [1]
```

- A request's blocks **don't need to be next to each other**. The block table maps "my
  token 37" → "block 6, offset 5" → **slot** `6 × 16 + 5 = 101`.
- Blocks are handed out **one at a time** as a request grows, and returned the moment it
  finishes. The most a request can waste is the unused part of its last block (< 16 tokens).
- **Exact accounting:** free memory = `allocator.num_free × bytes_per_block`. For Llama 3.2 1B:
  16 layers × 2 × 8 heads × 64 dims × 16 tokens × 2 bytes = **512 KB per block**.
  A 2 GB pool = 3,814 blocks = 61,000 tokens, shared by everyone.

The pool is **preallocated at startup** (`kv_cache_gb`), like vLLM's
`gpu_memory_utilization`, so serving never has to allocate memory on the fly.

## 3. One request model for everything

The scheduler now sees a request as just:

```
all_tokens = prompt_ids + output_ids
num_cached = how many of them have K/V in the cache
next chunk = all_tokens[num_cached : ...]
```

| situation | remaining = len(all_tokens) − num_cached |
|---|---|
| new request | the whole prompt → prefill (in chunks if needed) |
| decoding | exactly 1 (the newest output token) |
| resumed after preemption | prompt + output so far → recompute from scratch |

All three are the same operation: feed the next chunk, and sample a token when the chunk
reaches the end. That simplicity is what makes preemption easy.

## 4. Admission and preemption

```
each step:
1. DECODE   every running request needs 1 more slot; if its last block is full → 1 new block
            no free block? → PREEMPT the newest request: free its blocks, put it at the
                              FRONT of the queue (it keeps its output and is recomputed later)
2. PREFILL  continue half-done prompts, if their blocks fit
3. ADMIT    new requests only if their blocks fit AND 1% of the pool stays free (the watermark)
```

- **Watermark:** admitting until memory is 100% full means the very next step, when running requests
  grow, causes preemptions. Keeping a small reserve avoids that thrashing.
- **Why preempt the newest?** It has the least work done, so it's the cheapest to recompute,
  and the oldest requests (closest to finishing) keep going.
- **Recompute vs swap:** vLLM can also copy the victim's blocks to CPU memory and back. On a
  Mac, CPU and GPU share memory, so swapping would gain nothing. We recompute.

**Tested:** a pool of only 7 blocks, where each request needs 3–4 blocks: **5 preemptions**, and every
output is still **token-for-token identical** to running alone. All 7 blocks return to the pool.

## 5. Attention on a block pool: the hard part

Every decode request must attend to its own history, which is scattered across blocks.

### Attempt 1: gather, then normal attention

Copy each request's blocks into a padded batch `(B, 8, S_max, 64)`, then one standard attention
call with a mask for the padding.

Correct, but **slower than Phase 5**:

| decode step | contiguous (Phase 5) | paged + gather |
|---|---|---|
| 32 requests × 300 tokens | 73.6 ms | 80.6 ms |
| 32 requests × 1000 tokens | 82.0 ms | **123.9 ms** |

Measured by switching parts off one at a time: the **gather** was the main cost. It copies the
*whole* history of every request in every layer, on every step: about **1 GB per step** at 32 × 1000,
only for attention to read it once more. Gathering whole 16-token blocks instead of single tokens
was 2.5× faster in isolation, but barely helped inside the full step.

### Attempt 2: our own PagedAttention kernel

This is exactly the problem vLLM's **PagedAttention** CUDA kernel solves: **read K/V where they
are**, following the block table, without copying. MLX lets us write Metal kernels
(`mx.fast.metal_kernel`), so `engine/paged_attention.py` does that for decode:

```
one SIMD group (32 GPU threads) per (request, query head); each thread owns 2 of 64 dims
for each token t of this request:
    slot  = block_table[t / 16] * 16 + t % 16        ← read in place, no copy
    score = simd_sum(q · k[slot])                    ← 32 threads × 2 dims, summed in hardware
    online softmax: m = running max, l = Σ exp(s − m), acc = Σ exp(s − m) · v
                    when m grows, rescale l and acc by exp(m_old − m_new)
out = acc / l
```

**Online softmax** (the FlashAttention trick) computes `softmax(scores) @ V` in **one pass**
without ever storing the scores. Each head's tokens are also split across 8 SIMD groups that
work in parallel, and their partial `(m, l, acc)` are merged at the end with the same rescaling rule.

| | per layer, 32 requests × 1000 tokens |
|---|---|
| gather + attention | 4.31 ms |
| **our kernel** (8 SIMD groups/head) | **1.17 ms (3.7× faster)** |

Correct to **2e-7** vs standard attention (fp32). In the full model:

| decode step | contiguous (Phase 5) | paged + gather | **paged + kernel** |
|---|---|---|---|
| 8 × 300 | 31.6 ms | 34.0 ms | **30.1 ms** |
| 32 × 300 | 73.6 ms | 80.6 ms | **62.6 ms** |
| 32 × 1000 | 82.0 ms | 123.9 ms | **71.9 ms** |
| 64 × 300 | 105.2 ms | n/a | **76.9 ms (−27%)** |

The hand-written path (`fast=False`) keeps the gather version as the readable reference.

## 6. Other pieces

- **RoPE with a position per token.** In a batch, every request is at a different position. `mx.fast.rope`
  only takes one offset per call, so the paged path uses `apply_rope_positions()` (hand-written,
  one set of operations for all tokens).
- **Writing new K/V.** One scatter per layer for the whole batch: `k_pool[slot_mapping] = k`.
- **Metadata built once per step** (`build_paged_metadata`): positions, slot mapping, block tables,
  masks. All 16 layers share it. Cost: 0.13 ms for a 32-request decode step.

## 7. Results (`bench/benchmark_batch.py`)

```
32 requests          tok/s   TTFT avg   latency avg
cont32 (Phase 5)     266.4     2.2s       13.9s
paged32              251.9     2.4s       14.7s

64 requests          tok/s   TTFT avg   latency avg   KV actually used
cont32 (Phase 5)     210.7    12.6s       29.8s          n/a
paged32              238.5    11.3s       26.2s         314 MB
paged64              305.7     5.9s       23.7s         434 MB
```

How to read it:

- **At high concurrency paged wins clearly**: +45% throughput and half the TTFT at 64 requests,
  because a decode step with 64 requests costs 77 ms instead of 105 ms.
- **At 32 requests it's 5% behind.** Decode steps are faster, but prefill steps are 4.5% slower
  (437 vs 418 ms for 512 tokens: hand-written RoPE and block gathers in prefill). Prefill chunks have a
  single starting offset, so they could use fused RoPE. That's left as an improvement.
- **Exact memory use:** 434 MB of KV for 64 concurrent requests, out of a 2 GB pool. The scheduler
  knows this, so in production `max_num_seqs` can be large and memory decides admission.

## 8. Bugs and lessons from testing

1. **A test that claimed more than it checked.** `check_paged.py` reported `reused=False`: the
   64-block pool was so big that freed blocks were never handed out again, so "block reuse" wasn't
   tested at all. The fix: size the pool to exactly the peak demand, and *require* `reused=True`.
   **A test should prove the scenario it names actually happened.**
2. **My own arithmetic.** The first exact pool size was wrong (sequence C has 32 tokens, not 33).
   The test caught it.
3. **The preemption test didn't preempt.** 12 blocks happened to be exactly enough. I computed the
   real per-request block needs (start at 3, grow to 4), and 7 blocks forces it. Same lesson as 1.
4. **The paged design was slower until measured.** Paging is first a *memory-management* idea. Its
   speed depends on a kernel that reads blocks in place. Without one, paging costs speed; with one,
   it gains.

## Next: Phase 7, prefix caching

With fixed blocks, **identical prompt prefixes can share blocks**. Every chat request starts with
the same system prompt (~40 tokens here, often thousands in real apps). Hash each full block by its
tokens; if a new request's first blocks match, point its block table at the existing blocks and skip
computing them.
