# Phase 4: Benchmarking (and finding where the time goes)

**Goal:** a fair, repeatable benchmark to rerun after every phase. Then use it to explain
the gap to mlx-lm.
**Status:** ✅ done. The gap is **fully explained**: three changes, each measured, take us from
80–91% of mlx-lm to **100–104%** on decode.

| File | What it does |
|---|---|
| `bench/benchmark.py` | TTFT, prefill/decode tok/s, peak memory, KV size, % of hardware ceiling: ours vs mlx-lm, across prompt lengths. Saves results by label. |
| `bench/gap_analysis.py` | Experiment: adds one optimisation at a time (patched at runtime) and measures each |
| `bench/results/phase3.json` | Saved baseline for comparing later phases |

```bash
uv run python bench/benchmark.py --label phase3                    # full run, saved
uv run python bench/benchmark.py --label phase5 --compare phase3   # later: before/after
uv run python bench/benchmark.py --engine ours --lengths 128 --decode 32   # quick check
uv run python bench/gap_analysis.py
```

---

## 1. What to measure, and why each number matters

| metric | what the user feels | which phase it depends on |
|---|---|---|
| **TTFT** (time to first token) | "how long until it starts answering" | **prefill**: whole prompt at once, compute-bound |
| **decode tok/s** | "how fast the text flows" | **decode**: 1 token/step, memory-bound |
| **peak memory** | how many requests fit on the machine | weights + KV cache + temporary buffers |
| **% of ceiling** | how close to the hardware limit we are | decode efficiency |

They're measured **across prompt lengths** (128 → 2048) because some problems only appear
with long contexts. We'll see that below.

### The hardware ceiling for decode

Each decode step must read **every weight once** from memory (plus the KV cache), however
little compute one token needs:

```
ceiling tok/s = memory bandwidth / bytes read per step
              = 120 GB/s / (2.47 GB weights + KV cache)
              ≈ 48 tok/s    (at short contexts, M4)
```

No engine can decode a single request faster than this on this Mac. mlx-lm reaches ~75%;
that's typical, since real kernels never hit 100% of the spec-sheet bandwidth.

## 2. Making the comparison fair

Benchmarks are easy to get wrong. The rules in `benchmark.py`:

1. **Separate processes** for each engine (two models in one process ran out of 16 GB in Phase 1).
2. **Same input**: identical token ids from a fixed seed, exactly N tokens, no chat template.
3. **Same output length**: stop tokens are disabled, so every run generates exactly 128 tokens.
   Otherwise one engine might stop early and look faster.
4. **Warm-up run first**: Metal compiles GPU kernels on first use, and that time isn't
   part of serving.
5. **Same clock**: wall time from start until each token reaches Python, for both engines.

---

## 3. The baseline (Phase 3 engine)

```
engine   prompt  TTFT ms  prefill t/s  decode t/s  % ceiling  peak GB
ours        128      117         1096        33.2        69%     2.68
ours       2048     2439          840        29.0        61%     4.13
mlx-lm      128      157          815        36.4        75%     2.61
mlx-lm     2048     1615         1268        36.3        77%     3.01
```

Two **different** problems:

1. **A constant gap**: ~9% slower decode even at 128 tokens.
2. **A gap that grows with length**: mlx-lm stays flat at ~36 tok/s, while we drop to 29. Our
   TTFT is 1.5× slower and we use **+1.1 GB** more memory at 2048 tokens.

---

## 4. Finding the causes: one change at a time

`gap_analysis.py` adds one optimisation at a time. **Each variant is first checked against
the reference logits**, so a variant that's fast but wrong can't count.

```
variant                max diff  ok |   ctx  TTFT ms  decode t/s  peak GB
v0 baseline (ours)        1.000 yes |   128      112        32.7     2.68
                                    |  2048     2458        29.7     4.13
v1 + fused SDPA           0.750 yes |   128      111        33.7     2.65
                                    |  2048     1812        32.9     3.31
v2 + fused norm/rope      0.000 yes |   128      107        34.4     2.62
                                    |  2048     1721        33.7     3.01
v3 + async decode         0.000 yes |   128      108        37.7     2.62
                                    |  2048     1723        36.3     3.01
mlx-lm                              |   128      157        36.4     2.61
                                    |  2048     1615        36.3     3.01
```

### Cause 1: attention builds the full score matrix (the length-dependent gap)

Our attention computes `scores = q @ kᵀ` as a real array in **float32**. During prefill of
2048 tokens, per layer:

```
32 heads × 2048 × 2048 × 4 bytes = 537 MB      (and softmax makes another copy)
```

That's the extra 1.1 GB, and writing and reading it is slow. During decode, we also cast
the whole cached K/V to float32 every step, so the cost grows with context.

**Fix: `mx.fast.scaled_dot_product_attention`.** It's a single *fused* GPU kernel, in the
style of FlashAttention. It processes keys in small tiles and keeps a running softmax, so the
L × S matrix **never exists in memory**. It also handles GQA by itself.

Result at 2048: TTFT 2458 → 1812 ms, memory 4.13 → 3.31 GB, decode 29.7 → 32.9 tok/s.

> This is the most important idea in this phase. **Attention's memory problem is not the
> math, it's materialising the intermediate matrix.** FlashAttention made long contexts
> practical by never storing it. vLLM's PagedAttention kernel does the same while reading
> K/V from scattered blocks (Phase 6).

### Cause 2: many small kernels instead of one

Our RMSNorm is ~6 GPU operations (cast, square, mean, rsqrt, multiply, multiply), and RoPE is
~10. Each operation launches a kernel and reads/writes its whole input from memory.
`mx.fast.rms_norm` and `mx.fast.rope` do each in **one** kernel.

Result: +0.7 tok/s at 128 tokens, and our logits become **bit-identical to mlx-lm (max diff 0.000)**.
That confirms the remaining Phase 1 difference was exactly this: the same math, rounded at
different points.

### Cause 3: the CPU and GPU take turns instead of overlapping (the constant gap)

Our loop:

```
CPU: build step n graph ─► wait ··········· ─► read token ─► build step n+1 ─► wait ···
GPU:                       compute step n                                     compute n+1
                                              ▲ GPU sits idle here ▲
```

Python takes a few milliseconds per step to build the graph of 16 layers, and the GPU is
idle while it does. **Async decode** queues step n+1 *before* reading token n:

```python
nxt = step(y);  mx.async_eval(nxt)          # GPU starts step n
loop:
    after = step(nxt); mx.async_eval(after) # CPU builds step n+1 while GPU runs step n
    nxt.item()                              # read step n's token (usually already done)
    nxt = after
```

This works because MLX is lazy: `step(nxt)` can be described before `nxt` has a value.

Result: **+3.3 tok/s at 128 tokens** (34.4 → 37.7), the biggest single decode gain. Real
servers do the same thing: vLLM overlaps CPU scheduling with GPU execution.

---

## 5. Summary

| change | fixes | decode @2048 |
|---|---|---|
| Phase 3 engine | n/a | 29.7 (82% of mlx-lm) |
| + fused attention | O(L²) memory + float32 cache cast | 32.9 |
| + fused norm/rope | kernel launch overhead | 33.7 |
| + async decode | GPU idle while Python works | **36.3 (100%)** |

At 128 tokens: **37.7 vs 36.4 tok/s, 104% of mlx-lm**, 78% of the hardware ceiling.

TTFT at 2048 is still 7% behind (1723 vs 1615 ms). mlx-lm splits long prompts into chunks
for prefill, which is something to look at later.

### Lessons

1. **Measure across sizes.** At 128 tokens our attention looked fine; at 2048 it was the
   biggest problem.
2. **Change one thing at a time** and verify correctness before counting the speed.
3. **Know the ceiling.** Decode of one request is limited by memory bandwidth (~48 tok/s
   here). To go beyond that, process **more tokens per weight read**, i.e. many users at
   once. **That's Phase 5 (continuous batching).**

## 6. Hand-written vs fused: what the engine keeps

The findings are now **in the engine**:

- `Llama(args, fast=True)` (the default in `load_model`) uses `mx.fast.rms_norm`, `mx.fast.rope` and
  `mx.fast.scaled_dot_product_attention`.
- `fast=False` keeps the hand-written ops as the **readable reference**. `bench/check_logits.py`
  checks both paths. The fused path matches mlx-lm exactly (diff 0.0000); the hand-written one matches
  within bf16 noise.
- `Engine.generate_tokens()` uses async decode.

`uv run python bench/benchmark.py --label phase4 --compare phase3`:

```
engine   prompt  TTFT ms  decode t/s  peak GB        ours vs mlx-lm
ours        128      119        38.3     2.62        decode 101%
ours       2048     1735        36.9     3.01        decode 107%
ours: phase4 vs phase3
  prompt   128: decode  33.2 ->  38.3 t/s (+15%)   TTFT  117 ->  119 ms
  prompt  2048: decode  29.0 ->  36.9 t/s (+27%)   TTFT 2439 -> 1735 ms
```

One test needed attention after the switch: the bf16 chunked-prefill check flipped an argmax at
a position where the margin was 0.312 (`'This'` 13.625 vs `'The'` 13.312). Both logits drifted
down by ~0.375 together. That's bf16 drift (fp32 check: 0.0002), so the bf16 near-tie threshold
in `check_kv_cache.py` became 0.5, with the reason written in the code.
