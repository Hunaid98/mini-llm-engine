# Phase 1: The Llama model in MLX

**Goal:** write the model by hand in [engine/model.py](../engine/model.py) and get the same logits as
mlx-lm (`bench/reference/logits.npy`).
**Status:** ✅ done. In float32 we match mlx-lm to **0.00016**, and the bf16 test passes.

Files written in this phase:

| File | What it does |
|---|---|
| `engine/model.py` | The architecture: config, RMSNorm, RoPE, attention, MLP, block, full model |
| `engine/loader.py` | Reads `config.json` + `model.safetensors`, fills in the weights, loads the tokenizer |
| `bench/check_logits.py` | The Phase 1 test: compares our logits with the reference |

---

## 0. The big picture

An LLM is a function: **token ids in → one score (logit) per vocabulary word, for every position.**

```
"Explain what a KV cache is"  →  tokenizer  →  [128000, 128006, 882, ...]   (46 ids)
                                                         │
                                         embedding lookup (each id → 2048 numbers)
                                                         │
                                            ┌── transformer block ──┐
                                            │  RMSNorm → Attention  │  ×16
                                            │  RMSNorm → MLP        │
                                            └───────────────────────┘
                                                         │
                                                  final RMSNorm
                                                         │
                                  dot product with every word's embedding
                                                         │
                                    logits: (46 positions × 128256 words)
```

The logit row at position *i* answers: *"Given tokens 0..i, how likely is each word to come next?"*
For generation we only need the **last** row. Its argmax is the next token.

Our model's numbers (from `config.json`). Note that it is **Llama 3.2 1B**, not 3.1:

| name | value | meaning |
|---|---|---|
| `hidden_size` | 2048 | width of each token vector ("d_model") |
| `num_hidden_layers` | 16 | transformer blocks stacked |
| `num_attention_heads` | 32 | query heads |
| `num_key_value_heads` | 8 | K/V heads (GQA: 4 query heads share 1 K/V head) |
| `head_dim` | 64 | 32 heads × 64 = 2048 |
| `intermediate_size` | 8192 | MLP inner width (4× hidden) |
| `vocab_size` | 128256 | number of tokens |
| `rope_theta` | 500000 | RoPE base |
| `tie_word_embeddings` | true | the output layer reuses the embedding matrix |

Shape notation below: **B** = batch (1 for now), **L** = sequence length (46 in the test).

---

## Step 1: `ModelArgs`, the config

A dataclass filled from `config.json`. Nothing clever here, but every other class reads its
sizes from it, so the same code can later load **Llama 3.1 8B** (Phase 9) just by pointing
at a different folder.

---

## Step 2: RMSNorm

```python
y = x / sqrt(mean(x²) + eps) * weight
```

**What:** rescale every token vector so its "average size" (root mean square) is 1, then
multiply by a learned per-channel `weight` (2048 numbers).

**Why:** as data flows through 16 layers, vector magnitudes drift. Normalising the *input*
of each sub-layer keeps the numbers in a range the weights were trained for.

**Why RMS instead of LayerNorm:** LayerNorm also subtracts the mean and adds a bias.
Dropping those works just as well and costs a little less.

**Precision detail:** we square and average in **float32**. A sum of 2048 squares in bf16
(about 3 significant digits) loses accuracy. The result is cast back to bf16 afterwards.

Shape: `(B, L, 2048) → (B, L, 2048)`

---

## Step 3: RoPE, rotary position embeddings

**Problem:** attention by itself has no idea of order. "dog bites man" and "man bites dog"
would look the same. The model has to know *where* each token is.

**Idea:** take each 64-dim query/key vector, treat it as **32 pairs** of numbers (32 little
2-D arrows), and **rotate** each arrow by an angle that grows with position:

```
angle(position p, pair i) = p × inv_freq[i]
inv_freq[i] = 1 / theta^(2i/64)        theta = 500000
```

- Pair 0 spins fast (1 radian per token) and picks up fine, local order.
- Pair 31 spins very slowly and picks up coarse, long-range position.

**Why rotation works:** when attention takes the dot product `q · k`, the rotations
cancel into an angle of `(p_q − p_k)`. Attention therefore sees **relative distance**
("3 tokens back"), not absolute position. RoPE is applied to **q and k only**, never to v.

**"Non-traditional" pairing:** the HF Llama weights pair dimension `i` with `i + 32`
(first half with second half), not `i` with `i+1`:

```python
x1, x2 = x[..., :32], x[..., 32:]
out = concat([x1*cos − x2*sin,  x2*cos + x1*sin])
```

If you get this pairing wrong, the model runs but the output is garbage. It is the most
common bug at this step.

**Llama 3 scaling:** the model was trained on 8K contexts but is meant to handle 128K. The
slowest-spinning pairs would have to reach angles they never saw during training. Llama 3
adjusts the speeds:

| pair type | wavelength (tokens per full turn) | change |
|---|---|---|
| fast | < 2048 | unchanged (local order stays sharp) |
| slow | > 8192 | ÷ 32 (stretched so 128K fits in the trained range) |
| medium | 2048 – 8192 | smooth blend between the two |

**`offset` parameter:** `apply_rope(x, inv_freq, offset)` starts positions at `offset`.
It is unused for now. In Phase 3, when we feed one new token at position 47, RoPE needs
to know it is position 47 and not position 0.

✅ Check: our RoPE vs mlx-lm's `Llama3RoPE`: max diff **4.8e-7** (with offset too).

---

## Step 4: Attention with GQA

This is the only place where tokens exchange information. Every other layer works on
each token separately.

```
x (B, L, 2048)
 ├─ q_proj → (B, L, 2048) → reshape → (B, 32, L, 64)    32 query heads
 ├─ k_proj → (B, L,  512) → reshape → (B,  8, L, 64)     8 key heads
 └─ v_proj → (B, L,  512) → reshape → (B,  8, L, 64)     8 value heads
      │
   RoPE on q and k
      │
   GQA: repeat k, v 4×  → (B, 32, L, 64)
      │
   scores = q @ kᵀ / √64       → (B, 32, L, L)     "how relevant is token j to token i"
   scores += causal mask        (−∞ above the diagonal: no peeking at the future)
   weights = softmax(scores)    (each row sums to 1)
   out = weights @ v            → (B, 32, L, 64)   weighted mix of earlier tokens' values
      │
   merge heads → (B, L, 2048) → o_proj → (B, L, 2048)
```

**Q, K, V intuition:**
- **Query:** "what am I looking for?"
- **Key:** "what do I contain?"
- **Value:** "what I hand over if you pick me"

**Why divide by √64:** dot products of 64-dim vectors grow with dimension. Without scaling,
softmax saturates (one weight ≈ 1, the rest ≈ 0) and learning stalls.

**Causal mask:** token 5 may only look at tokens 0–5. That makes a single forward pass
equal to "predict the next token at every position" at once.

```
        j=0  j=1  j=2
i=0  [   0   −∞   −∞ ]
i=1  [   0    0   −∞ ]
i=2  [   0    0    0 ]
```

**GQA, grouped-query attention (important for serving):** 32 query heads but only
8 K/V heads. Each K/V head serves a group of 4 query heads. Quality stays about the same,
but **K and V are 4× smaller**. This is what we will store in the KV cache in Phase 3, so
GQA directly means 4× more users or 4× longer contexts in the same memory.

**Precision:** scores and softmax in float32 (softmax with exponentials is sensitive).

**Cost:** the `(L, L)` score matrix grows with the square of the length. Phase 3 (KV cache)
and later fused kernels exist largely because of this.

---

## Step 5: MLP (SwiGLU)

```python
out = down_proj( silu(gate_proj(x)) * up_proj(x) )
silu(g) = g * sigmoid(g)
```

After attention mixed information *between* tokens, the MLP processes each token
**separately**. It holds most of the model's stored knowledge.

- `up_proj`: 2048 → 8192, the candidate features
- `gate_proj`: 2048 → 8192, then SiLU: a soft on/off switch for each feature
- multiply: keep only the features the gate lets through
- `down_proj`: 8192 → 2048, back to the residual width

The MLP holds **83% of each block's parameters** (50.3M of 60.8M).

---

## Step 6: Transformer block (pre-norm residual)

```python
h   = x + attention(rmsnorm(x))
out = h + mlp(rmsnorm(h))
```

The **residual stream** `x` runs straight through all 16 blocks. Each sub-layer reads a
normalised copy and **adds** its contribution. Gradients flow easily during training, and
at inference you can think of each layer as making a small edit to a shared scratchpad.

---

## Step 7: The full model

```python
h = embed_tokens(tokens)            # (B, L) ints → (B, L, 2048), a table lookup
for layer in 16 layers: h = layer(h)
h = norm(h)
logits = h @ embed_tokens.weightᵀ   # (B, L, 2048) @ (2048, 128256) → (B, L, 128256)
```

**Tied embeddings:** the 128256 × 2048 matrix that turns ids into vectors is reused
(transposed) to turn the final vector back into word scores. That saves 263M parameters,
over 20% of this small model.

**Naming:** module attributes mirror the checkpoint keys exactly
(`model.layers.0.self_attn.q_proj.weight` ↔ `self.model.layers[0].self_attn.q_proj.weight`).
That makes the loader a one-liner, and `strict=True` fails loudly on any typo or shape mismatch.

**`_inv_freq`:** the RoPE speeds are computed once in `__init__`. The leading underscore
keeps them out of `parameters()`, so the loader doesn't look for them in the weights file.

---

## Parameter count (matches the loaded 1.236B)

| part | calculation | params |
|---|---|---|
| embedding (shared with output) | 128256 × 2048 | 262.7 M |
| per layer: q, o | 2 × 2048 × 2048 | 8.4 M |
| per layer: k, v | 2 × 2048 × 512 | 2.1 M |
| per layer: MLP | 3 × 2048 × 8192 | 50.3 M |
| per layer: 2 norms | 2 × 2048 | 0.004 M |
| **× 16 layers** | 16 × 60.8 M | 973.1 M |
| final norm | 2048 | ~0 |
| **total** | | **1.236 B** → × 2 bytes (bf16) ≈ **2.47 GB** |

---

## Results

`uv run python bench/check_logits.py`:

```
Loaded model: 1.236B parameters
max abs diff:           1.0000
mean abs diff:          0.0567
argmax match:           45/46 positions
last-token top-5 overlap: 5/5
next token (ours / ref): 'A' / 'A'
  pos 9: argmax differs, ref top-2 margin 0.125 -> near-tie, OK
PASS
```

### Why isn't the bf16 diff zero? (an important lesson)

The first run "failed" with a max diff of 1.0 and one argmax mismatch. To find out whether
that was a bug or rounding, both models were run in **float32**:

| comparison | max diff | argmax |
|---|---|---|
| **ours fp32 vs mlx-lm fp32** | **0.00016** | 46/46 |
| mlx-lm bf16 vs mlx-lm fp32 | 1.29 | 46/46 |
| ours bf16 vs mlx-lm fp32 | 1.10 | 45/46 |

- The math is identical (0.00016).
- bf16 has only 8 bits of precision. Near a logit of 25 the gap between neighbouring
  representable numbers is 0.125, and errors pile up over 16 layers.
- mlx-lm's own bf16 output is *further* from the exact answer than ours.
- Position 9 is a near-tie: two candidates 0.136 apart even in float32. Any bf16
  implementation can flip it.

**Takeaway for the whole project:** always compare against a high-precision reference, and
judge bf16 differences by *"same predictions except near-ties"*, never by exact equality.
Different kernels (vLLM, TensorRT, MLX) never give bit-identical logits.

### End-to-end generation (greedy, no KV cache)

Prompt: *"Explain what a KV cache is in two sentences."*
Output: *"A K-V cache (also known as a key-value cache) is a data structure that stores data
in a way that allows for fast lookups,"* (coherent ✅)

| | tokens/sec |
|---|---|
| ours, no cache (re-runs all previous tokens every step) | **10.5** |
| mlx-lm baseline (KV cache + fused kernels) | 37.6 |

The 3.5× gap is the motivation for the next phases: generating token 76 currently
recomputes the K and V of tokens 0–75, which haven't changed. **Phase 3 stores them (the KV
cache).**

---

## What's next

- **Phase 2:** `engine/sampler.py`: greedy, temperature, top-k, top-p. Plus a proper generation loop.
- **Phase 3:** `engine/kv_cache.py`: `Attention` receives a cache, appends the new k/v, and
  `apply_rope` uses `offset = cache length`. Prefill (whole prompt once) vs decode (1 token per step).
- Later swap-ins for speed: `mx.fast.rope`, `mx.fast.rms_norm`,
  `mx.fast.scaled_dot_product_attention` (fused kernels, same math as what we wrote).

  ## Notes
  [transformers] PyTorch was not found. Models won't be available and only tokenizers, configuration and file/data utilities can be used.
  Loaded model: 1.236B parameters
  Forward pass on 46 tokens: 93 ms
  logit range (ref):      [-22.62, 41.00]
  max abs diff:           1.0000
  mean abs diff:          0.0567
  argmax match:           45/46 positions
  last-token top-5 overlap: 5/5
  [transformers] Ignoring clean_up_tokenization_spaces=True for BPE tokenizer TokenizersBackend. The clean_up_tokenization post-processing step is designed for WordPiece tokenizers and is destructive for BPE (it strips spaces before punctuation). Set clean_up_tokenization_spaces=False to suppress this warning, or set clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output=True to force cleanup anyway.
  next token (ours / ref): 'A' / 'A'
    pos 9: argmax differs, ref top-2 margin 0.125 -> near-tie, OK

  PASS: model.py matches the reference
