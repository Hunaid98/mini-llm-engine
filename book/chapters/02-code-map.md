# The code map and one request's journey

## The machine and the baseline (Phase 0)

| | |
|---|---|
| Machine | MacBook Air M4, 16 GB unified memory, 8-core GPU, ~120 GB/s memory bandwidth |
| Framework | MLX: Apple's array framework; runs on the Metal GPU, evaluates lazily |
| Development model | Llama 3.2 1B Instruct, bf16 (1.236 B parameters, 2.47 GB) |
| Final model | Llama 3.1 8B Instruct, 4-bit |
| Python tooling | `uv` (environments and dependencies), Python 3.12 |

`setup.sh` installs everything and checks that MLX sees the GPU. `download_model.sh` fetches the weights.
`bench/baseline.py` runs **mlx-lm**, a mature reference engine, and does two things:

- prints its speed: **37.6 tok/s** generation, 2.54 GB peak memory, the bar to match;
- saves `bench/reference/tokens.npy` and `logits.npy`: the exact outputs our own model must reproduce in Phase 1.

**Why start with a reference?** Without one, "the model produces fluent text" is the only check, and a model
can produce fluent text while being subtly wrong. A saved set of logits turns correctness into a number.

## Every file and its job

| File | Job | Phase |
|---|---|---|
| `engine/model.py` | The Llama network: RMSNorm, RoPE, attention, MLP, blocks; single, batched and paged forward passes | 1, 3, 4, 5, 6 |
| `engine/loader.py` | Reads `config.json` + safetensors into the model; 4-bit support | 1, 9 |
| `engine/sampler.py` | Turns logits into a token: greedy, temperature, top-k, top-p | 2 |
| `engine/kv_cache.py` | `KVCache` (one request), `PagedKVCache` (block pool), allocators, prefix hashes | 3, 6, 7 |
| `engine/paged_attention.py` | Our Metal PagedAttention decode kernel | 6, 9 |
| `engine/scheduler.py` | `Request`, `Scheduler`: who runs each step, memory admission, preemption, prefix lookup | 5, 6, 7 |
| `engine/engine.py` | `Engine` (one request, async decode) and `LLMEngine` (continuous batching) | 2–7 |
| `server/api.py` | FastAPI OpenAI-compatible server, engine thread, streaming | 8 |
| `bench/check_*.py` | Correctness tests, one per phase | all |
| `bench/benchmark*.py`, `load_test.py`, `gap_analysis.py` | Speed measurements | 4–8 |
| `notes/*.md` | The phase notes this book is built from | all |

## One request, start to finish

This is what happens when a client sends `POST /v1/chat/completions` with `stream: true`, in the final engine:

1. **HTTP handler** (`server/api.py`, `chat()`): validates the fields into `SamplingParams`, applies the Llama
   chat template, and tokenizes (`tokenize=False`, then `encode(add_special_tokens=False)` to avoid a double BOS).
   It puts `("add", ids, params, stream)` into the engine thread's inbox and starts awaiting its own asyncio queue.
2. **Engine thread** (`EngineThread._run`) drains the inbox and calls `LLMEngine.add_request()`, which creates a
   `Request` in state WAITING.
3. **Scheduling** (`Scheduler.schedule()`): running requests get their decode token first. Then the remaining
   token budget (512 per step) goes to prompts. When the new request is admitted:
   - `on_admit`: its prompt's block hashes are looked up in the prefix cache, and every hit becomes a shared
     block, so those tokens are skipped;
   - blocks for the rest are allocated from the pool, but only if they fit (plus a 1% reserve);
   - a chunk of its prompt (up to the budget) goes into this step's batch.
4. **Forward pass** (`Llama.forward_paged`): all requests' new tokens are flattened into one row.
   `build_paged_metadata` computes positions, pool slots and block tables once. Then 16 layers run:
   projections and MLP for all tokens at once, RoPE with each token's own position, new K/V written into the
   pool, and attention: **our Metal kernel** for decoding requests, a gather for prompt chunks.
5. **Sampling** (`LLMEngine._sample`): only requests that are due a token. One `argmax` if everyone is greedy,
   otherwise each request with its own parameters and random key.
6. **Bookkeeping** (`LLMEngine.step`): `num_cached` grows, newly full blocks are registered in the prefix cache,
   stop tokens and `max_tokens` end requests, and finished requests release their blocks (which stay cached).
7. **Back to the client**: the engine thread pushes each token id to the request's queue
   (`call_soon_threadsafe`). The handler detokenizes incrementally, checks stop strings, and sends an SSE chunk.
   At the end it sends `finish_reason`, usage (including cached tokens), and `data: [DONE]`.
8. **If the client disconnects**: the handler sends `("abort", id)`, and the scheduler removes the request and
   frees its blocks immediately.

The rest of the book explains each of these steps: why it exists and how it was built.
