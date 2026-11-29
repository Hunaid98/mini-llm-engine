# Phase 8: OpenAI-compatible server with streaming

**Goal:** put the engine behind an HTTP API that any OpenAI client, SDK or tool can use.
**Status:** ✅ done. `/v1/chat/completions` (streaming and not), `/v1/models`, `/metrics`.
11/11 tests pass using the **official `openai` Python client**. **433 tok/s** with 32 concurrent users.

| File | What it does |
|---|---|
| `server/api.py` | FastAPI app, engine thread, incremental detokenizer, SSE streaming |
| `engine/engine.py` | `abort_request()`, `stats()` |
| `engine/scheduler.py` | `abort()`: frees a request's blocks immediately |
| `bench/check_server.py` | End-to-end tests with the `openai` client |
| `bench/load_test.py` | Load tester for **any** OpenAI-compatible server (ours or vLLM) |

```bash
uv run --group server python -m server.api                    # http://127.0.0.1:8000/v1
uv run --group server python bench/check_server.py
uv run --group server python bench/load_test.py --concurrency 1 8 32
```

> `--group server` matters. A plain `uv run` re-syncs the environment to the default dependencies
> and removes FastAPI/uvicorn/openai again (seen during this phase).

Use it from any OpenAI client:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
for chunk in client.chat.completions.create(
        model="llama-3.2-1b-instruct", stream=True,
        messages=[{"role": "user", "content": "Explain KV caching"}]):
    print(chunk.choices[0].delta.content or "", end="")
```

---

## 1. Architecture: one GPU thread, many HTTP requests

```
HTTP handlers (asyncio, many at once)            engine thread (exactly one, owns the GPU)
──────────────────────────────────────           ─────────────────────────────────────────
POST /v1/chat/completions                         loop:
  tokenize with the chat template                    drain inbox: add / abort requests
  inbox.put(("add", ids, params))      ────────►     outs = engine.step()  ← continuous batching
  await token ids on its own queue     ◄────────     push each new token to its request's queue
  detokenize → stream SSE chunks                     (sleep on the inbox when idle)
client disconnects / stop string hit
  inbox.put(("abort", id))             ────────►     scheduler.abort() → KV blocks freed now
```

- **Why one thread for the engine?** The scheduler and the KV pool are shared state; with one owner
  there are no locks and no races. HTTP handlers never touch MLX.
- **Cross-thread handoff.** The engine thread pushes into asyncio queues with
  `loop.call_soon_threadsafe` (asyncio isn't thread-safe; this is the documented way).
- **The engine is built inside its thread.** See the bug below.

## 2. Streaming (Server-Sent Events)

The OpenAI streaming format: one `data: {json}` line per chunk, then `data: [DONE]`:

```
data: {"choices":[{"delta":{"role":"assistant","content":""}}], ...}
data: {"choices":[{"delta":{"content":"1"}}], ...}
data: {"choices":[{"delta":{"content":","}}], ...}
...
data: {"choices":[{"delta":{},"finish_reason":"length"}], ...}
data: {"choices":[],"usage":{"prompt_tokens":46,"completion_tokens":60,...}}   ← if include_usage
data: [DONE]
```

### Incremental detokenization

Text is produced token by token, but a character can span several tokens (🔥 is 4 bytes, and a token
may hold half of it). Decoding everything each time is correct but O(n²). The TGI/vLLM trick:
decode a **small window twice**, with and without the newest tokens, and emit the difference.
Hold back while the result ends in an incomplete character (`�`). Tested: identical to
`tokenizer.decode` on text with accents, emoji (including skin-tone modifiers) and Japanese.

It runs in the HTTP handler, so the engine thread only does GPU work.

## 3. Features and how they map onto the engine

| API field | Implementation |
|---|---|
| `temperature`, `top_p`, `top_k`, `seed` | `SamplingParams` per request (Phase 2); `top_k` is an extension, like vLLM |
| `max_tokens` / `max_completion_tokens` | `SamplingParams.max_tokens` |
| `stop` | Checked on the *text* in the handler: cut at the match, `abort` the request, `finish_reason: "stop"` |
| `stream`, `stream_options.include_usage` | SSE as above |
| `usage.prompt_tokens_details.cached_tokens` | `num_prefix_hit` from prefix caching (Phase 7), like OpenAI reports it |
| client disconnect | `abort` → the request leaves the batch and its blocks are freed immediately |
| invalid parameters | `SamplingParams` validation → HTTP 400 |

`GET /metrics` shows live engine state:

```json
{"tokens_generated": 27408, "running": 0, "waiting": 0, "preemptions": 0,
 "kv_blocks_total": 3814, "kv_blocks_free": 3814, "kv_usage": 0.0,
 "prefix_cache_hit_rate": 0.758, "prefix_cache_evictions": 0}
```

## 4. Bugs found while building it

1. **"There is no Stream(gpu, 0) in current thread"**, and the client hung forever.
   - MLX gives each thread its own GPU command stream. The model was loaded on the main thread
     and run on the engine thread.
   - Giving the engine thread a new stream wasn't enough. Some arrays were created **lazily** on
     the main thread (e.g. the RoPE frequencies computed in `__init__`) and stay tied to its stream.
   - **Fix: build the whole engine inside the engine thread.** Every MLX array then belongs to the
     thread that evaluates it.
   - **Second fix: a crash must never hang clients.** The engine thread now catches errors, sends
     an HTTP 500 to every waiting request, aborts them, and keeps serving.
2. **Streaming text ≠ non-streaming text** in the first test run. I checked the cause rather than
   assuming it:
   - The detokenizer reproduces `tokenizer.decode` exactly.
   - Streaming == non-streaming when both reuse the cached prefix.
   - The difference was cached vs uncached prefill: run #1 (no cache) said "cache (also", later runs
     (32 cached tokens) said "cache, also". The logits at that token: `' ('=24.250` vs `','=24.125`,
     **0.125 apart = one bf16 step**. The same near-tie lesson as Phases 1–6.
   - Fix: the test warms the cache first, so both compared requests take the same path.
3. **`httpx` missing.** This `openai` version ships its own `httpx2`. The test uses that instead of
   adding a dependency.

## 5. Tests (`bench/check_server.py`)

```
PASS  GET /v1/models
PASS  streaming text == non-streaming text (greedy)
PASS  usage reported (non-streaming and include_usage)
PASS  16 concurrent streams all complete           2.9s, up to 16 requests batched together
PASS  requests were really batched                 peak running = 16
PASS  stop string cuts the output                  '1'
PASS  same seed -> same text
PASS  prefix cache: second request reports cached prompt tokens   48 of 68
PASS  client disconnect -> request aborted, all KV blocks free    free 3814/3814
PASS  invalid parameter -> HTTP 400
```

## 6. Load test (`bench/load_test.py`, Llama 3.2 1B, M4)

```
clients requests out tok/s  TTFT p50  TTFT p95  ITL p50  ITL p95 per-user tok/s
      1        8      30.5     0.06s     0.09s   29.6ms   41.3ms           33.8
      4        8     132.0     0.15s     0.18s   28.4ms   29.6ms           35.2
     16       32     286.6     0.27s     0.35s   54.5ms   60.0ms           18.4
     32       64     432.5     0.53s     0.67s   64.8ms   69.2ms           15.4
     64      128     437.1     8.02s     9.27s   64.9ms   75.5ms           15.4
```

How to read it:

- **1 → 4 clients: 4.3× throughput, each user sees no slowdown** (34–35 tok/s). Decode is
  memory-bound, so the extra tokens ride along for free (Phase 5).
- **4 → 16:** the time between tokens doubles. That's the MLX matmul kernel switch at ~16 rows found
  in Phase 5, not something the server adds.
- **32 → 64 clients:** throughput is saturated (~435 tok/s) because `max_num_seqs=32`. The extra 32
  clients **wait in the queue**, which is why TTFT jumps from 0.5 s to 8 s. A real deployment either
  raises `max_num_seqs` (more throughput, slower per user) or adds machines.
- **The trade-off every provider tunes:** total throughput (cost per token) against per-user speed
  and TTFT (user experience).

## Next: Phase 9, Llama 3.1 8B in 4-bit

Same engine, a model 8× bigger, compressed to 4 bits per weight.
