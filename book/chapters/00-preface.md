# Preface

This book explains **mini-llm-engine**: an LLM inference engine built from scratch on a MacBook Air (M4, 16 GB)
with Apple's MLX framework. It serves Llama models over an OpenAI-compatible API and implements, by hand, the
ideas that make production systems like vLLM fast: the KV cache, continuous batching, a paged KV cache with a
custom PagedAttention kernel, and prefix caching.

It was written so that you can come back months later and understand **what every piece of the code does,
why it exists, and how we know it works.**

## How the project was built

The project went in phases. Each phase fixed the biggest problem left by the previous one, and each one was
**measured** before and after:

| Phase | What was built | What it solved |
|---|---|---|
| 0 | Setup + mlx-lm baseline | A reference to compare against (37.6 tok/s) |
| 1 | The Llama model by hand | Our own forward pass, logits match the reference |
| 2 | Sampling + generation loop | The model writes text (10.6 tok/s) |
| 3 | KV cache | Stop recomputing the past: 5.2× faster decode |
| 4 | Benchmark + optimisations | Fused kernels, async decode: matches mlx-lm |
| 5 | Continuous batching | Many users at once: 7.3× throughput |
| 6 | Paged KV cache + Metal kernel | Exact memory management, +45% at 64 users |
| 7 | Prefix caching | Shared prompts computed once: 4.7× throughput |
| 8 | OpenAI-compatible server | Any OpenAI client can use it, with streaming |
| 9 | Llama 3.1 8B in 4-bit | Code ready and tested; model download pending |
| 10 | vLLM on a cloud GPU | Plan and tooling ready (needs a cloud account) |

## How each chapter is organised

Every phase chapter follows the same pattern:

1. **The problem**: what was slow, wrong or missing.
2. **The idea**: the concept that solves it, explained from first principles.
3. **The code**: what was written and where it lives.
4. **The proof**: tests that show it is correct. Usually the strict check is in float32, where results must match exactly.
5. **The numbers**: benchmarks before and after.
6. **The bugs and lessons**: what went wrong while building it, and what that teaches.

Phases often changed code written in earlier phases (for example, attention was rewritten three times). Each
phase chapter therefore ends with a **"How this code looks today"** box, so you always know what the final
version does.

## Three ideas that run through the whole book

- **Decode is limited by memory, not compute.** Producing one token reads every weight once. Almost every
  serving technique (batching, paging, quantization) is a way to get more useful work out of each read.
- **bf16 is never bit-identical.** Two correct implementations differ by rounding. Correctness is judged in
  float32 (exact) and by "same predictions except near-ties" in bf16. This one rule settled most of the
  "is this a bug?" questions in the project.
- **Measure, then change one thing.** Several obvious-looking improvements turned out slower when measured
  (for example, the first paged attention). Every speed claim in this book comes from a benchmark you can rerun.
