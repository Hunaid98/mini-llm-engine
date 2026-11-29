# Phase 3: KV cache (prefill + decode)

**Goal:** stop recomputing the past. Each token's keys and values are computed **once**,
stored, and reused on every later step.
**Status:** ✅ done. **5.2× faster decode** (6.1 → 31.4 tok/s), which is 83% of mlx-lm.
The output matches the uncached model to 0.00006 in float32.

| File | Change |
|---|---|
| `engine/kv_cache.py` | New: `KVCache` (per layer, grows in 256-token chunks) + `make_cache()` |
| `engine/model.py` | Attention takes a cache; RoPE uses `offset`; mask handles cached tokens; GQA without copies; `last_only` |
| `engine/engine.py` | Prefill + decode loop; `use_cache` flag for comparison |
| `bench/check_kv_cache.py` | Tests: cache vs no cache, in fp32 and bf16 |

---

## 1. The problem (from Phase 2)

To generate token number *n*, Phase 2 ran the model on **all n tokens** again:

```
step 1:  [The cat sat]            → "on"      3 tokens through 16 layers
step 2:  [The cat sat on]         → "the"     4 tokens
step 3:  [The cat sat on the]     → "mat"     5 tokens
...                                            n tokens at step n  →  total ~ n²/2
```

But look at what attention needs: for the newest token, its **query**, plus the **keys and
values of all tokens so far**. The K and V of "The", "cat", "sat" are **exactly the same** at
step 3 as they were at step 1. A token's K/V in a layer depend only on that token and the
tokens *before* it (causal mask), and those never change.

So we recomputed the same numbers over and over. Phase 2 got slower as the reply grew
(10.6 → 8.6 tok/s) for exactly this reason.

---

## 2. The idea

```
PREFILL (once):   [The cat sat] ──► model ──► "on"
                       │
                       └─ store K,V of all 3 tokens, in every layer  → cache: 3 tokens

DECODE (repeat):  ["on"] ──► model ──► "the"      only 1 token goes in!
                     │          ▲
                     │          └── attention reads K,V of the 3 cached tokens + itself
                     └─ append K,V of "on"                                 → cache: 4 tokens
```

| | without cache | with cache |
|---|---|---|
| tokens through the model per step | all n | **1** |
| attention per step | n × n scores | 1 × n scores |
| MLP / projections per step | n tokens | **1 token** |

The MLP and projections are most of the compute (Phase 1: 83% of a block's parameters sit in the
MLP), and with the cache they now process 1 token instead of n.

### Two phases with different characters

- **Prefill:** many tokens at once means big matrix multiplies, so the GPU is busy computing
  (*compute-bound*). It decides the **TTFT** (time to first token).
- **Decode:** 1 token per step means tiny multiplies, but the GPU must still **read all 2.5 GB
  of weights** every step. Speed is limited by memory bandwidth (*memory-bound*). It decides
  **tokens/sec**.

This split is the basis of everything in serving. Continuous batching (Phase 5) exists
because decode wastes compute: reading 2.5 GB of weights to process one token is
inefficient, so you process *many users' tokens* per weight read.

---

## 3. What exactly is stored

Per layer: **keys after RoPE, and values**, shape `(B, 8 KV heads, tokens, 64)`.

- **After RoPE:** the position is already rotated in, so it never has to be recomputed.
- **8 heads, not 32:** stored *before* the GQA expansion. This is where GQA pays off.

**Memory per token** (Llama 3.2 1B, bf16):

```
16 layers × 2 (K and V) × 8 heads × 64 dims × 2 bytes = 32 KB per token
```

| context | KV cache (GQA, 8 heads) | if it had 32 KV heads |
|---|---|---|
| 250 tokens (our test) | 8 MB | 32 MB |
| 8K tokens | 256 MB | 1 GB |
| 128K tokens (max) | **4.3 GB** | 17 GB |

For one long conversation the cache can be **bigger than the model** (2.5 GB). With many users,
**KV cache memory is the main limit on how many requests a server can handle at once**.
Phases 6–7 (paged cache, prefix caching) are all about using that memory well.

---

## 4. Code changes, one by one

### 4.1 `KVCache.update()`: append and return everything

```python
cache.update(k_new, v_new)   # (B, 8, L_new, 64)
→ returns all keys, values   # (B, 8, offset + L_new, 64)
```

**Growing in chunks:** the simple version `keys = concatenate([keys, k_new])` copies the
**whole** cache every step, which adds up to O(n²) copying. Instead we reserve space in
blocks of 256 tokens and write each new token into a free slot. We only reallocate once
every 256 tokens. (Phase 6 takes this further: fixed blocks that never move.)

### 4.2 RoPE with `offset`

A decoded token is at position 50, not 0. Without the offset, every new token would get
position 0's rotation and the model would think all of them come first.

```python
offset = cache.offset            # tokens already stored
q = apply_rope(q, inv_freq, offset)
k = apply_rope(k, inv_freq, offset)
```

This is why `apply_rope` got an `offset` parameter back in Phase 1.

### 4.3 The causal mask with cached tokens

New token *i* sits at position `offset + i` and may see keys `0 … offset+i`. The mask is now
**(L new × S total)** instead of square:

```
offset=2, L=2         j=0  j=1  j=2  j=3
i=0 (position 2)   [   0    0    0   -∞ ]
i=1 (position 3)   [   0    0    0    0 ]
```

Decoding **1** token needs **no mask**: it may see everything in the cache plus itself.

### 4.4 GQA without copying

Phase 1 did `mx.repeat(k, 4)` to turn 8 KV heads into 32. With a cache, that would copy the
**whole cache ×4 on every step**. Instead we regroup the queries:

```python
q: (B, 32, L, 64) → (B, 8, 4, L, 64)      8 groups of 4 query heads
k: (B,  8, S, 64) → (B, 8, 1, S, 64)      size-1 axis: broadcast to the 4, no copy
scores = q @ kᵀ → (B, 8, 4, L, S)
```

Same math, no copy. The Phase 1 logits check gave **exactly** the same numbers after this change.

### 4.5 `last_only`

Generation only needs the last position's logits. Prefill of a 2,000-token prompt would
otherwise compute a 2,000 × 128,256 output matrix (half a trillion operations) and throw
away all but one row.

### 4.6 The engine loop

```python
cache = make_cache(16)
next_input = prompt_ids                      # prefill
loop:
    logits = model(next_input, cache, last_only=True)
    tok = sample(logits)
    next_input = [tok]                       # decode: only the new token
```

---

## 5. The bug we hit (worth remembering)

The first test run failed badly: logits off by **40**, even in float32, with argmax matching at
only 2 of 64 positions. A difference that big in float32 means a real bug, not rounding
(the Phase 1 lesson, applied the other way around).

The data-structure test alone (no model) also failed, which pointed straight at `KVCache`:

```python
grow = mx.zeros(...)
self.keys, self.values = grow, grow    # ← BOTH names point to the SAME array
self.keys[...] = k                     # writes into that array
self.values[...] = v                   # writes into the SAME array → keys overwritten by values
```

MLX slice-assignment modifies the array **in place**, so `keys` ended up holding values, and
every attention score was computed against the wrong data. The fix is two separate
`mx.zeros(...)` buffers.

**Lessons:**
1. Test the data structure **on its own** first. The small test found the bug before any
   model debugging was needed.
2. `a = b = zeros()` is a classic trap in any language with in-place updates
   (NumPy, PyTorch, MLX).
3. A wrong cache doesn't crash. The model still runs and still produces fluent-looking text
   for a while. Only comparing logits catches it.

---

## 6. Results

### Correctness: `uv run python bench/check_kv_cache.py`

```
PASS  cache returns exactly what was stored, across growth  capacity=768
PASS  capacity grows in 256-token chunks
PASS  [bf16] prefill+decode == no cache   max diff 2.50e-01, argmax 63/64 (1 near-tie)
PASS  [bf16] chunked prefill == no cache  max diff 1.06e+00, argmax 63/64 (1 near-tie)
PASS  [bf16] last_only == last row
PASS  [fp32] prefill+decode == no cache   max diff 5.72e-05, argmax 64/64
PASS  [fp32] chunked prefill == no cache  max diff 1.43e-04, argmax 64/64
PASS  [fp32] last_only == last row
```

In float32 the cache gives **the same answer** (0.00006). Chunked prefill (prompt fed in pieces
of 10) also passes. It tests the offset mask, which we'll need for long prompts and
continuous batching later.

### Speed (M4 MacBook Air, 49-token prompt, 200 tokens greedy)

| | TTFT | decode tok/s | peak memory |
|---|---|---|---|
| Phase 2, no cache | 61 ms | 6.1 | |
| **Phase 3, KV cache** | **61 ms** | **31.4** (5.2×) | 2.56 GB |
| mlx-lm | ~94 ms | 37.9 | 2.54 GB |

TTFT is the same with and without the cache. Prefill does the same work either way; the cache
only helps the steps *after* the first token.

### "Same text: False" (checked, not assumed)

Greedy text with and without cache was identical for **193 tokens**, then split at token 194:

```
"...the model adds a positional encoding to the embedding. This"
no cache: ' positional' 20.625  vs ' encoding' 20.5    margin 0.125 (1 bf16 step)
cache:    ' positional' 20.5    vs ' encoding' 20.5    margin 0.000
```

A near-tie: the two paths compute in a different order (1×S vs S×S matmuls), bf16 rounds
differently, and the tie flips. The fp32 test shows the math is identical.

---

## 7. Where the remaining 17% vs mlx-lm goes (next steps)

1. **Hand-written ops = many small GPU kernels.** Our RMSNorm, RoPE and attention launch
   several kernels each. mlx-lm uses fused ones (`mx.fast.rms_norm`, `mx.fast.rope`,
   `mx.fast.scaled_dot_product_attention`).
2. **Float32 attention:** we cast the cached K/V to float32 on every step.
3. **No overlap between CPU and GPU:** `.item()` waits for the GPU each step before Python
   prepares the next one. mlx-lm uses `mx.async_eval` to queue the next step while the current
   one runs.

**Phase 4 (benchmark script)** will measure these properly (TTFT, tok/s, memory across
prompt lengths), so each later optimisation can be judged by numbers.
