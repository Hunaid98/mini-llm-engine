# Phase 9: Llama 3.1 8B in 4-bit

**Goal:** serve a model 6.5× bigger (8 billion parameters) on the same 16 GB Mac, by storing its weights in 4 bits.
**Status:** the code is **ready and tested**: 4-bit loading, the larger head size in our kernel, and the
untied output layer. The model download (~4.5 GB) is waiting, because the disk had only ~9 GB free.

## Why 4-bit

| | Llama 3.2 1B bf16 | Llama 3.1 8B bf16 | Llama 3.1 8B 4-bit |
|---|---|---|---|
| Parameters | 1.24 B | 8.0 B | 8.0 B |
| Weight memory | 2.47 GB | ~16 GB (doesn't fit) | **~4.5 GB** |
| Decode ceiling (120 GB/s ÷ weights) | ~48 tok/s | n/a | **~26 tok/s** |
| KV cache per token | 32 KB | 128 KB | 128 KB |

The bf16 8B model is as big as the whole Mac's memory. In 4-bit it fits with room for the KV cache, and because
decode is memory-bound, smaller weights are also **faster**.

## How 4-bit quantization works

Weights are split into **groups of 64**. Each group stores:

```
q       the weights as 4-bit integers 0..15      (8 of them packed into one uint32)
scale   one float per group
bias    one float per group
real weight ≈ scale × q + bias                  ("affine" quantization)
```

Cost: 64 × 4 bits + 2 × 16 bits = 288 bits per 64 weights ≈ **4.5 bits per weight**. The matrix multiply
unpacks the integers on the fly (`nn.QuantizedLinear`), so the full-precision weights never exist in memory.

## What changed in the code

1. **`engine/loader.py`**: the config says `{"quantization": {"group_size": 64, "bits": 4}}`. Before loading,
   `nn.quantize(model, ..., class_predicate=...)` swaps **exactly the layers that have `.scales` in the file**
   for their quantized versions. Then the usual strict `load_weights` fills them.
2. **`engine/model.py`**: the tied output layer now uses `embed_tokens.as_linear(h)`, which works for plain and
   quantized embeddings. Llama 3.1 8B has a separate `lm_head`, handled by the existing branch.
3. **`engine/paged_attention.py`**: the kernel was written for head_dim 64 (each of 32 threads owned 2 dims).
   8B uses head_dim 128, so each thread now owns `head_dim / 32` dims (a template constant `DPT`).
   Tested against standard attention for 64 and 128: max error ≤ 5e-7.

## How it was tested without the download

The 1B model was quantized **in memory** (`nn.quantize`), its weights taken as if they were a 4-bit checkpoint
file, and loaded through the new `build_model()` path:

```
quantized checkpoint keys for q_proj: [...q_proj.biases, ...q_proj.scales, ...q_proj.weight]
4-bit model: 0.70 GB of weights (bf16: 2.47 GB) | argmax agrees with bf16 reference at 38/46 positions
```

**38 of 46, not 46.** This is real approximation error, different from the bf16 near-ties of earlier chapters.
4-bit rounding changes the model a little, and small models feel it most. 8B models tolerate 4-bit much better,
which is why "big model in 4-bit" usually beats "small model in 16-bit".

## Remaining steps (when there is disk space)

```bash
uv run hf download mlx-community/Meta-Llama-3.1-8B-Instruct-4bit --local-dir models/Meta-Llama-3.1-8B-Instruct-4bit
uv run python bench/baseline.py models/Meta-Llama-3.1-8B-Instruct-4bit      # mlx-lm speed + reference logits
uv run python bench/check_logits.py models/Meta-Llama-3.1-8B-Instruct-4bit  # our model vs reference
uv run --group server python -m server.api --model models/Meta-Llama-3.1-8B-Instruct-4bit
```

Note that `baseline.py` overwrites `bench/reference/`, so keep a copy of the 1B reference first. Also expect
the 2 GB KV pool to hold ~16,000 tokens (128 KB each), a quarter of what it holds for the 1B model.
