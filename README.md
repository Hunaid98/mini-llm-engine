# mini-llm-engine

**A from-scratch LLM inference server for Apple Silicon, built on [MLX](https://github.com/ml-explore/mlx).**
It covers the same main ideas production engines like vLLM use (KV caching, continuous batching, paged attention with a custom Metal kernel, prefix caching), behind an OpenAI-compatible streaming API.

The Llama architecture, sampler, KV cache, scheduler, block allocator, attention kernel and HTTP server are all written by hand in this repository. `mlx-lm` is used only as a **reference**: to check our logits and as the speed baseline.

| | Result |
|---|---|
| Correctness | Logits match the reference implementation to **1.6e-4** (float32) |
| Single-stream decode | **37.7 tok/s, 104% of mlx-lm** (78% of the M4 memory-bandwidth ceiling) |
| Continuous batching | **7.3× throughput** over one-at-a-time serving (33 → 241 tok/s) |
| Paged KV cache + custom Metal kernel | **3.7× faster** paged attention than gathering blocks; **+45%** throughput at 64 concurrent requests |
| Prefix caching | **4.7× throughput, 8× faster time-to-first-token** with a shared 1,000-token system prompt |
| HTTP server | **433 tok/s** across 32 concurrent users through the official `openai` client |

*All numbers: Llama 3.2 1B Instruct (bf16) on a MacBook Air M4, 16 GB.*

---

## The problem

Running an LLM for **one** person is simple: load the weights, call the model in a loop. Serving **many** people at once on limited hardware is a different problem, and it's the one every LLM API provider has to solve:

1. **Decode is memory-bound.** Each generated token reads every weight from memory (~2.5 GB here) while the GPU's compute units sit mostly idle. One user leaves most of the hardware unused.
2. **Recomputing the past is quadratic.** Without caching, token *n* re-processes all *n − 1* earlier tokens.
3. **Requests vary in length.** Batching them naively ("static batching") leaves slots idle while the longest request finishes, and new users wait in line.
4. **KV memory gets fragmented.** Per-request buffers waste reserved-but-unused memory and make it impossible to know how many more requests will fit.
5. **Prompts repeat.** System prompts, chat history and shared documents get prefilled again for every request, which costs compute and time-to-first-token.

This project solves each of these in turn, measures each step, and puts the result behind an API that existing OpenAI tools can call.

## How it was solved

| Phase | Technique | What it fixes | Measured result |
|---|---|---|---|
| 1 | Llama 3 architecture by hand (RMSNorm, RoPE, GQA, SwiGLU) | Foundation | Logits within 1.6e-4 of mlx-lm |
| 2 | Sampler: greedy, temperature, top-k, top-p | Turns logits into text | 16/16 statistical sampler checks |
| 3 | KV cache (prefill / decode split) | Quadratic recomputation | **5.2× faster** decode (6.1 → 31.4 tok/s) |
| 4 | Benchmark harness + gap analysis (fused attention, fused norm/RoPE, async decode) | Unexplained gap to the reference | 82% → **100–104%** of mlx-lm |
| 5 | Continuous batching with chunked prefill and a token budget | Idle GPU, head-of-line blocking | **7.3×** throughput, first token **30× sooner** |
| 6 | Paged KV cache, block allocator, preemption, **custom Metal PagedAttention kernel** | Fragmentation, no memory accounting | 306 tok/s at 64 requests (**+45%**) |
| 7 | Prefix caching: chained block hashes, ref counts, LRU eviction | Repeated prefill | **4.7×** throughput, **92%** of prompt tokens reused |
| 8 | FastAPI server: SSE streaming, abort on disconnect, `/metrics` | Real clients | 433 tok/s at 32 concurrent users |

Each phase has a write-up in [`notes/`](notes/) covering the design, the measurements and the bugs found along the way.

## Architecture

```
 OpenAI client / curl / any SDK
            │  HTTP + Server-Sent Events
            ▼
 ┌─────────────────────────── server/api.py ───────────────────────────┐
 │ asyncio handlers: chat template → token ids → per-request queue     │
 │ incremental detokenizer → SSE chunks; abort on client disconnect    │
 └──────────────┬───────────────────────────────────────▲──────────────┘
                │ inbox (add / abort)                    │ new tokens
                ▼                                        │
 ┌──────────── engine thread (single owner of the GPU) ─┴──────────────┐
 │ LLMEngine.step()                                                    │
 │   Scheduler      admission by free KV blocks, chunked prefill,      │
 │                  token budget, preemption                           │
 │   PrefixCaching  hash → block lookup, ref counts, LRU eviction      │
 │   Allocator                                                         │
 │   Model          flattened batch forward over the paged KV pool     │
 │   PagedAttention custom Metal kernel, reads K/V from blocks         │
 │   Sampler        greedy / temperature / top-k / top-p               │
 └─────────────────────────────────────────────────────────────────────┘
```

## Repository layout

```
engine/
  model.py            Llama architecture; single, batched and paged forward passes
  loader.py           safetensors + config loading, tokenizer
  sampler.py          SamplingParams and sampling strategies
  kv_cache.py         KVCache, BlockAllocator, PagedKVCache, PrefixCachingAllocator
  paged_attention.py  PagedAttention decode kernel written in Metal
  scheduler.py        Request lifecycle, admission, chunked prefill, preemption, abort
  engine.py           Engine (single stream) and LLMEngine (batched serving), CLI
server/
  api.py              OpenAI-compatible FastAPI server
bench/
  check_*.py          Correctness tests (one per phase)
  benchmark*.py       Performance benchmarks
  load_test.py        Load tester for any OpenAI-compatible endpoint
  results/            Saved benchmark runs
notes/                Design notes and findings, one per phase
```

## Getting started

**Requirements:** Apple Silicon Mac, Python 3.11–3.12, [uv](https://docs.astral.sh/uv/), and access to [Llama 3.2 1B Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) on Hugging Face.

```bash
./setup.sh                          # creates the environment and checks MLX sees the GPU
uv run hf auth login                # Hugging Face read token
./download_model.sh                 # ~2.5 GB into ./models
uv run python bench/baseline.py     # reference speed + reference logits for the tests
```

### Generate from the command line

```bash
uv run python -m engine.engine "Explain what a KV cache is in two sentences."
uv run python -m engine.engine "Write a haiku about GPUs" --temperature 0.8 --top-p 0.9 --seed 1
```

### Run the server

```bash
uv run --group server python -m server.api            # http://127.0.0.1:8000/v1
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
stream = client.chat.completions.create(
    model="llama-3.2-1b-instruct",
    messages=[{"role": "user", "content": "Explain KV caching"}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="")
```

Server options: `--max-num-seqs`, `--max-num-batched-tokens`, `--kv-cache-gb`, `--no-prefix-caching`, `--host`, `--port`, `--model`.

Endpoints: `POST /v1/chat/completions` (streaming and non-streaming), `GET /v1/models`, `GET /metrics`.

## Testing

Correctness comes first. A speed-up only counts if the outputs are still right, so every optimisation has a test that compares against a trusted result.

| Test | What it proves |
|---|---|
| `check_logits.py` | Our model's logits match mlx-lm's on a fixed prompt (float32 and bf16) |
| `check_sampler.py` | Each sampling strategy, using hand-made logits with known answers; 20,000-draw statistical tests for the random ones |
| `check_kv_cache.py` | Cached decode produces the same logits as the uncached model (max diff 6e-5 in float32) |
| `check_batch.py` | A batched forward pass equals each sequence run alone |
| `check_scheduler.py` | The full engine produces **token-for-token identical** output batched, paged and **under forced preemption** |
| `check_paged.py` | Paged attention is correct with scattered blocks, block reuse, and block sizes 16 and 4 |
| `check_prefix_cache.py` | Allocator unit tests (ref counts, hashing, eviction) and identical outputs while the cache hits |
| `check_server.py` | End-to-end through the official `openai` client: streaming == non-streaming, usage reporting, 16 concurrent streams really batched, stop strings, seeded determinism, prefix-cache hits, KV blocks freed on client disconnect, HTTP 400 on bad input (11/11 pass) |

```bash
uv run python bench/check_logits.py
uv run python bench/check_sampler.py
uv run python bench/check_kv_cache.py
uv run python bench/check_batch.py
uv run python bench/check_scheduler.py
uv run python bench/check_paged.py
uv run python bench/check_prefix_cache.py
uv run --group server python bench/check_server.py
```

### Testing principles used

- **Compare against a reference, not against expectations.** Phase 1 is done only when logits match an independent implementation.
- **Separate numerical noise from bugs.** bf16 carries ~3 significant digits, so near-tied tokens can legitimately flip. Tests check float32 tightly and bf16 within a measured tolerance. A float32 difference of 40 meant a real bug, which turned out to be two cache buffers aliasing the same array.
- **A test must prove its scenario actually happened.** The block-reuse and preemption tests initially passed without reusing or preempting anything. They now size the pool exactly and assert that reuse and preemption occurred.
- **Statistical tests for randomness.** Sampling distributions are checked over thousands of draws with explicit tolerances.

## Benchmarking

```bash
uv run python bench/benchmark.py --label run1                   # ours vs mlx-lm across prompt lengths
uv run python bench/benchmark.py --label run2 --compare run1    # before/after comparison
uv run python bench/benchmark_batch.py                          # sequential vs static vs continuous
uv run python bench/benchmark_prefix.py                         # prefix caching on vs off
uv run --group server python bench/load_test.py --concurrency 1 8 32
```

The benchmarks are built to be fair: each engine runs in its own process on identical token ids, stop tokens are disabled so output lengths match, there's a warm-up run before timing (Metal compiles kernels on first use), and every result is reported as a percentage of the hardware's memory-bandwidth ceiling.

### Server load test (Llama 3.2 1B, M4)

| Concurrent users | Throughput (tok/s) | TTFT p50 | Inter-token p50 |
|---|---|---|---|
| 1 | 31 | 59 ms | 30 ms |
| 4 | 132 | 148 ms | 28 ms |
| 16 | 287 | 269 ms | 54 ms |
| 32 | **432** | 534 ms | 65 ms |

`load_test.py` works against any OpenAI-compatible endpoint, so the same script can benchmark vLLM or another server.

## Notable engineering problems

- **Aliased KV buffers.** In-place slice assignment into a shared `mx.zeros` buffer caused keys to be overwritten by values. It was caught by a data-structure-only test before any model code was involved.
- **Closing the gap to the reference.** Profiling each change on its own showed three causes: O(L²) attention memory plus a float32 cache cast, kernel-launch overhead from unfused norm/RoPE, and the GPU idling while Python scheduled the next step. Fixing all three took decode from 82% to 100–104% of mlx-lm.
- **Paging was slower until it had its own kernel.** Gathering K/V blocks into contiguous memory cost 50% at long contexts. A Metal kernel that reads blocks in place made paged attention 3.7× faster than the gather.
- **MLX thread-bound streams.** Arrays created lazily on the main thread can't be evaluated on the engine thread. The fix was to build the whole engine inside its own thread, and to make engine errors return HTTP 500 to waiting clients instead of leaving them hanging.

## Roadmap

- [ ] Llama 3.1 8B Instruct, 4-bit quantized
- [ ] Head-to-head comparison with vLLM on a cloud GPU, using the same `load_test.py`
- [ ] Chunked prefill for long single prompts (TTFT at 2,048 tokens is still ~7% behind mlx-lm)

## Acknowledgements

The design follows ideas from the [vLLM / PagedAttention paper](https://arxiv.org/abs/2309.06180) and [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) (continuous batching). Built on Apple's [MLX](https://github.com/ml-explore/mlx).
