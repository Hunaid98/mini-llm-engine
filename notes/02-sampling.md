# Phase 2: Sampling and the generation loop

**Goal:** turn the model (logits in Phase 1) into something that *writes*: pick a next token,
append it, repeat until done.
**Status:** ✅ done. 16/16 sampler checks pass, and generation works with streaming.

| File | What it does |
|---|---|
| `engine/sampler.py` | `SamplingParams` + greedy, temperature, top-k, top-p, `sample()` |
| `engine/engine.py` | `Engine`: chat → token ids, the generation loop, streaming text, timing stats, CLI |
| `bench/check_sampler.py` | Tests the sampler on hand-made logits (no model needed) |

Try it:

```bash
uv run python -m engine.engine "Explain what a KV cache is in two sentences."          # greedy
uv run python -m engine.engine "Write a haiku about GPUs" --temperature 0.8 --top-p 0.9 --seed 1
uv run python bench/check_sampler.py
```

---

## 0. The big picture

The model only ever does one thing: **sequence in → a score for every possible next token.**
Generation is a loop around it:

```
prompt ids ──► model ──► logits of LAST position (128256 scores)
   ▲                           │
   │                       sampler   ← temperature, top-k, top-p
   │                           │
   └──── append token ◄── next token id ──► stop if <|eot_id|> or max_tokens
```

Only the **last** row of logits matters for generation. The row at position *i* predicts token
*i+1*, and we only need the token after the end.

---

## 1. Lessons from Phase 1 that shaped this phase

| Phase 1 lesson | What we did in Phase 2 |
|---|---|
| bf16 has ~3 digits; sums over many numbers go wrong | Sampler casts logits to **float32** first. Top-p sums 128K probabilities. |
| Near-ties make greedy outputs diverge between correct engines | Sampler tested on **hand-made logits** with known answers, not "same text as mlx-lm" |
| Random results need a robust test | **Statistical** tests: 20,000 draws, compare frequencies with ±1.5% tolerance |
| Two models in one process crashed the Mac | All generation tests run in **one process, one model** |
| `apply_chat_template` returned text | `encode_chat()` uses the recipe that matched `tokens.npy` (`tokenize=False` → `encode(add_special_tokens=False)`) |

---

## 2. Greedy

```python
next = argmax(logits)
```

Always take the highest score. It's deterministic and good for facts, code and tests. Its
weakness is long outputs: it can loop ("…a data structure that… a data structure that…"),
because once a pattern is the most likely continuation it stays the most likely.

`temperature=0` means greedy in our API (the same convention as OpenAI and vLLM).

---

## 3. From logits to probabilities: softmax

```
probs[i] = exp(logit[i]) / Σ exp(logit[j])
```

Every logit becomes a positive number and they all sum to 1. **Sampling** = drawing a token
at random with these probabilities. A token with prob 0.4 gets picked 40% of the time.

A useful trick used everywhere below: to **forbid** a token, set its logit to **−∞**.
`exp(−∞) = 0`, so after softmax its probability is exactly 0 and the rest renormalise
automatically.

---

## 4. Temperature

```python
logits = logits / T
```

Example with probabilities `[0.4, 0.3, 0.2, 0.1]`:

| T | resulting probabilities | effect |
|---|---|---|
| 0.3 | `[0.67, 0.26, 0.07, 0.01]` | sharper: the top token dominates |
| 1.0 | `[0.40, 0.30, 0.20, 0.10]` | unchanged |
| 3.0 | `[0.30, 0.28, 0.24, 0.19]` | flatter: closer to uniform |

**Why it works:** dividing by T < 1 makes the *gaps* between logits bigger, and softmax
turns bigger gaps into much bigger probability ratios (it's exponential).

---

## 5. Top-k

**Keep only the k highest-scoring tokens**, forbid the rest.

```python
kth = k-th largest logit per row          # mx.partition: no full sort needed
logits = where(logits < kth, −∞, logits)
```

`top_k=2` on `[0.4, 0.3, 0.2, 0.1]` → `[0.4, 0.3]` renormalised = `[4/7, 3/7]` = `[0.57, 0.43]`.

**Weakness:** k is fixed. After "The capital of France is", the right answer is 1 token, and
k=40 lets 39 wrong ones in. On an open question 40 may be too few.

---

## 6. Top-p (nucleus sampling)

**Keep the smallest set of most-likely tokens whose probabilities add up to at least p.**
The size of the set adapts to how confident the model is.

```
sorted probs:          0.40  0.30  0.20  0.10        p = 0.5
running sum:           0.40  0.70  0.90  1.00
mass BEFORE the token: 0.00  0.40  0.70  0.90        keep while < p
keep?                   yes   yes    no    no
```

The 0.30 token is kept because before it we only had 0.40, which hasn't reached 0.5 yet.
Using "mass *before*" also guarantees the top token is always kept, even for tiny p.

The test shows the adaptivity: with `p=0.8`, a confident row `[0.9, 0.05, …]` keeps **1**
token, and a flat row `[0.25, 0.25, 0.25, 0.25]` keeps **4**.

**Implementation detail, scattering back:** we decide in *sorted* order but must apply the
decision in *vocabulary* order:

```python
order   = argsort(-probs)          # order[i]   = vocab id of the i-th most likely token
inverse = argsort(order)           # inverse[j] = rank of vocab id j
keep    = keep_sorted[inverse]     # back to vocab order
```

The "shuffled order" test catches a bug where this step is skipped. That bug passes any
test whose logits happen to be already sorted.

---

## 7. The pipeline order and why filters matter

```
logits → float32 → ÷ temperature → top-k → top-p → softmax → random draw
```

This is the same order HF transformers and vLLM use. Temperature comes first, so top-p
measures probability mass *after* temperature reshaped it.

**Real output, same prompt, same seed, T = 1.5:**

| filters | output |
|---|---|
| none | "The ocean is a vast and mysterious natural ecosystem including sal Youth bonus};_TICKIENCE” envelop — Sustainable(pDXgiene U zengin중에 треб…" |
| top-k=40, top-p=0.9 | "The ocean is a vast and diverse ecosystem covering over 70% of the Earth's surface, featuring breathtaking landscapes, intricate habitats…" |

Why: with 128,256 tokens, each junk token has a tiny probability, but there are **tens of
thousands** of them. Together they carry real probability, and high temperature makes that
worse. One bad pick derails the context and every later token gets worse. Top-k and top-p
cut that long tail off.

Typical settings: chat `T=0.7, top_p=0.9`; code or facts `T=0`; creative `T=1.0, top_p=0.95`.

---

## 8. Randomness and seeds

```python
key = mx.random.key(seed)
for each step:
    key, step_key = mx.random.split(key)   # new, independent randomness each step
    token = categorical(logits, key=step_key)
```

Same seed → same key sequence → **identical output** (tested: `same as above: True`).
Different seed → different text. Each step needs a *new* key: reusing one key every step
would correlate the choices.

---

## 9. The generation loop (`engine.py`)

```python
ids = prompt_ids
for _ in range(max_tokens):
    logits = model(ids)               # (1, L, vocab), the WHOLE sequence, every step
    next_id = sample(logits[:, -1], params, key)
    if next_id in stop_ids: break     # <|eot_id|> = "assistant finished its turn"
    ids.append(next_id)
```

**Stop tokens:** Llama 3 ends a turn with `<|eot_id|>` (128009). We also stop on
`<|end_of_text|>` (128001) and `<|eom_id|>` (128008). `finish_reason` reports `"stop"`
(model ended) or `"length"` (hit `max_tokens`), the same values as the OpenAI API (useful in Phase 8).

### Streaming text without breaking characters

One character can be split across tokens. For example 🔥 is 4 bytes, and a token can hold
half of it. Decoding half a character gives `�` (U+FFFD).

```python
text = decode(all_generated_ids)       # decode everything so far
if text.endswith("�"): wait       # incomplete character: hold back
else: emit text[len(already_printed):]
```

Tested: the emoji prompt streamed `['🔥', '💥', '🌪', '️']` with no broken characters.

### Metrics

- **TTFT (time to first token):** what the user feels as delay before anything appears.
  It includes processing the whole prompt.
- **Decode tokens/sec:** speed after the first token, i.e. how fast text flows.

---

## 10. Results

`bench/check_sampler.py`: **16/16 PASS**:

```
PASS  greedy picks argmax per row
PASS  T=1 matches probs                freqs=[0.395 0.305 0.202 0.099]
PASS  T=0.3 sharpens to expected       freqs=[0.666 0.261 0.067 0.007] expected=[0.67 0.257 0.066 0.007]
PASS  T=3.0 flattens
PASS  top_k=2 keeps exactly the 2 best
PASS  top_k=2 renormalises to 4/7, 3/7 freqs=[0.565 0.435 0. 0.]
PASS  top_k=1 == greedy (50 random rows)
PASS  top_p=0.3 / 0.5 / 0.75 / 1.0 keep the right sets
PASS  top_p works on shuffled order
PASS  top_p=0.5 renormalises to 4/7, 3/7
PASS  top_p is per-row (confident row keeps 1, flat row keeps 4)
PASS  full vocab bf16: every sample is inside the top-50
PASS  same key -> same tokens
```

Generation (M4 MacBook Air, Llama 3.2 1B bf16, **no KV cache**):

| run | prompt | output | TTFT | decode |
|---|---|---|---|---|
| short answer | 46 tok | 35 tok | 93 ms | **10.6 tok/s** |
| longer answer | 46 tok | 80 tok | 353 ms | **8.6 tok/s** (slows down as the sequence grows) |
| mlx-lm baseline | | | | 37.6 tok/s |

### The problem this exposes

Generating token number *n* re-runs the model on **all n previous tokens**, even though their
keys and values in every layer are exactly the same as last step. The work per step grows
with length, so the total for a reply grows with length², and we can see it slowing down
(10.6 → 8.6 tok/s).

**Phase 3, the KV cache:** compute each token's K and V **once**, store them per layer, and
on each new step feed **only the one new token**. The pieces are already in place:
`apply_rope(x, inv_freq, offset)` takes the starting position, and the loop has a single
place where the model is called.
