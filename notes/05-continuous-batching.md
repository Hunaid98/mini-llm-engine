# Phase 5: Continuous batching

**Goal:** serve many users at once, efficiently.
**Status:** ✅ done. **7.3× more throughput** than one-at-a-time (33 → 241 tok/s). The first
token arrives **30× sooner** on average (74 s → 2.4 s), and every request gets exactly the
tokens it would get alone.

| File | What it does |
|---|---|
| `engine/model.py` | `forward_batch()`: many sequences in one forward pass ("flattened batch") |
| `engine/scheduler.py` | `Request`, `Scheduler`: who runs each step, chunked prefill, token budget |
| `engine/engine.py` | `LLMEngine`: `add_request()`, `step()`, `generate_batch()` |
| `bench/check_batch.py` | Batched logits == each sequence alone (fp32 + bf16, both code paths) |
| `bench/check_scheduler.py` | Full engine: batched output == alone, token for token |
| `bench/benchmark_batch.py` | Sequential vs static vs continuous, 32 requests |

```bash
uv run python bench/check_batch.py
uv run python bench/check_scheduler.py
uv run python bench/benchmark_batch.py
```

---

## 1. Why batching: the decode step is mostly waiting for memory

From Phase 4: each decode step reads **all 2.5 GB of weights** to produce **one** token. The
GPU spends most of the step waiting for memory, and its compute units sit almost idle.

So give it more work for the same memory read. Measured (one decode step, 200-token contexts):

| tokens in the step | step time | tokens/sec |
|---|---|---|
| 1 | 28.2 ms | 35 |
| 4 | 28.8 ms | 139 |
| 8 | 31.4 ms | **255** |
| 32 | 72.1 ms | **444** |

**8 tokens cost almost the same as 1.** The weights are read once and used 8 times.
This is the core economics of LLM serving: a single user is expensive, and a full batch is cheap per token.

---

## 2. Static vs continuous batching

**Static batching:** gather 8 requests, run them together until **all 8** finish, then take the next 8.

```
slot 1: ████░░░░░░░░░░░░░░░░   (34-token answer, then idle)
slot 2: ████████████████████   (250-token answer)
slot 3: ████████░░░░░░░░░░░░
         ↑ new requests wait here although slots are free
```

Requests have very different output lengths, so most slots sit empty waiting for the longest one.

**Continuous batching** (Orca paper, 2022; vLLM): the batch is rebuilt **every step**. A finished
request leaves immediately and a waiting one takes its slot on the next step.

```
slot 1: ████▓▓▓▓▓▓▓▓▒▒▒▒▒▒▒▒   (3 different requests, back to back)
slot 2: ████████████████████
slot 3: ████████▓▓▓▓▓▓▓▓▓▓▓▓
```

Same batch size, no idle slots. Measured: **continuous-8 is 2× faster than static-8**.

---

## 3. The flattened batch (`model.forward_batch`)

Sequences have different lengths and different cache sizes. Instead of padding them into a
rectangle, we concatenate all new tokens into **one row**:

```
seq A decoding:   [a]
seq B decoding:   [b]            → tokens = [a, b, c1, c2, c3]    shape (1, 5)
seq C prefilling: [c1 c2 c3]
```

| layer | how it handles the batch |
|---|---|
| embedding, RMSNorm, MLP, q/k/v/o projections | **all 5 tokens at once**: weights read once (~99% of the weights) |
| attention | **per sequence**: slice out A's tokens, use A's cache, A's RoPE offset, A's mask |

Norms and MLP work on each token independently, so it doesn't matter which sequence a token
belongs to. Attention is the only place where sequences must be kept apart. A must never
see B's keys.

At the end we take each sequence's **last** new token, because only that one predicts the
next token. That gives `(N sequences, vocab)` logits.

A nice side effect: **prefill and decode can share a step.** A new request's prompt chunk goes
in the same forward pass as everyone else's decode token.

---

## 4. The scheduler (`engine/scheduler.py`)

Every step builds one batch under two limits:

- `max_num_seqs`: how many requests can be active at once (each holds a KV cache in memory)
- `max_num_batched_tokens`: how many tokens per step (caps how long one step can take)

```
budget = 512
1. DECODE   every running request with a finished prompt → 1 token each
2. PREFILL  half-done prompts continue, oldest first     → as many tokens as the budget allows
3. ADMIT    waiting requests start while a slot is free  → their prompt (or a first chunk)
after the step: finished requests leave → slot free next step
```

### Why decode goes first

A user who is already reading a streamed answer should never stall. Decode costs 1 token per
request, so it's cheap to always include.

### Chunked prefill: why the token budget matters

Without a budget, a new request with a 4,000-token prompt makes that step take ~3 seconds,
and **every other user's text freezes for 3 seconds**. With a 512-token budget the prompt goes
in over 8 steps, and other users keep getting a token every step. The new user waits a little
longer for their first token; everyone else's stream stays smooth. vLLM does the same.

### Request lifecycle

```
WAITING ──admit──► PREFILL ──last prompt chunk──► DECODE ──stop token / max_tokens──► FINISHED
                   (num_computed grows)           (1 token per step)                 (cache freed)
```

A mid-prompt chunk produces no token (`samples=False`). Its logits are ignored.

### Per-request sampling

Each request keeps its **own** `SamplingParams` and its **own random key**. If every request in
the step is greedy, one `argmax` covers the whole batch. Otherwise each row is sampled with its
own settings. The key is split the same way as in the single-request engine, so a seeded
request produces **the same text batched or alone**.

---

## 5. Correctness

### Model level: `bench/check_batch.py`

Four sequences on a messy schedule: different prompt lengths, chunked prefill, decode, one
joining late, two leaving early, prefill and decode mixed. Each sequence's logits are compared
with running it alone.

```
PASS  [fp32 fused] seq A (5 steps, 44 tokens): batched vs alone max diff 2.88e-05, argmax 5/5
PASS  [fp32 fused] seq B (6 steps, 28 tokens): batched vs alone max diff 1.86e-05, argmax 6/6
...   (16/16 pass: fused + hand-written, fp32 + bf16)
```

### Engine level: `bench/check_scheduler.py`

Tight limits force every path: max 3 at once (others queue), 32-token budget (all prompts
chunked), different output lengths. In fp32, outputs must be **identical** to running alone:

```
PASS  never more than 3 requests in a step  max=3
PASS  prompts were prefilled in chunks (budget 32)  6 partial-prompt chunks
PASS  prefill and decode mixed in the same step  4 mixed steps of 26
PASS  greedy  req 0..4  batched == alone
PASS  sampled req 0..4 (seeds 0-4) batched == alone
```

---

## 6. Results (`bench/benchmark_batch.py`)

32 requests at t=0, prompts 72–237 tokens, outputs 34–250 tokens (4,891 tokens total):

```
mode      wall s   tok/s speedup tok/step TTFT avg TTFT p95 latency avg peak GB
seq        147.5    33.2    1.0x      1.0    74.3s   135.8s       78.8s    2.65
static8     54.9    89.0    2.7x      2.7    24.3s    48.7s       28.7s    2.79
cont4       40.8   119.8    3.6x      3.8    17.8s    34.1s       22.5s    2.79
cont8       26.8   182.6    5.5x      6.6     9.3s    20.1s       14.8s    2.79
cont16      25.1   194.7    5.9x     11.3     6.7s    16.9s       16.7s    2.79
cont32      20.3   240.7    7.3x     19.4     2.4s     4.5s       15.4s    2.84
```

How to read it:

- **Throughput 7.3×** for **+0.2 GB** of memory. The extra memory is just the KV caches
  (32 KB/token).
- **static8 vs cont8:** same batch size, 2× the throughput. `tok/step` shows why: static
  averaged 2.7 busy slots out of 8, continuous averaged 6.6.
- **TTFT** (wait for the first token) drops from 74 s to 2.4 s. With sequential serving, the
  32nd user waits for 31 complete answers before anything happens.
- **Latency vs batch size:** from cont16 to cont32, average latency doesn't improve, because
  each step takes longer with more requests in it. Bigger batches give more throughput, but each user's
  tokens arrive a bit slower. Real servers tune `max_num_seqs` for this trade-off.

### Why 8 → 16 gains only 7%: investigated

Same tokens, three ways (step time):

```
tokens | (a) B seqs x 1 tok | (b) 1 seq x B tok | (c) weights only, no attention
    8  |        31.2 ms     |        29.3 ms    |        26.1 ms
   12  |        36.6 ms     |        32.2 ms    |        29.0 ms
   16  |        60.6 ms     |        47.2 ms    |        43.8 ms
   32  |        71.9 ms     |        48.7 ms    |        47.9 ms
```

Two separate causes:

1. **The matmul kernel changes at about 16 rows** (column c: 29 → 44 ms, then flat to 32). That's
   inside MLX's matrix multiply, not our code. Past it, 32 tokens cost the same as 16.
2. **Our per-sequence attention loop**: (a) − (b) = +13 ms at 16 sequences, +23 ms at 32 (≈0.7 ms
   per sequence). Each sequence gets its own small attention call, cache update and mask in
   each of the 16 layers. That's thousands of tiny GPU operations, plus the Python work to describe them.

## 7. Limits of this version and what comes next

1. **Attention is a Python loop over sequences.** The fix is to put all sequences' K/V in **one
   shared memory pool** and do attention for the whole batch in one call → **Phase 6 (paged KV
   cache)**.
2. **Memory is reserved per request in 256-token chunks**, and there's no admission control
   based on free memory. `max_num_seqs` is a guess. A paged cache allocates fixed-size blocks
   on demand, knows exactly how much memory is free, and can admit requests by real capacity.
3. **No CPU/GPU overlap in batched mode.** The scheduler needs to see each step's tokens
   (stop? finished?) before building the next batch, so `LLMEngine.step()` is synchronous. The
   single-request engine overlaps (Phase 4, +10%). vLLM handles this with "async scheduling".
4. **Duplicate prompts are recomputed.** Every request with the same system prompt prefills it
   again → **Phase 7 (prefix caching)**.
