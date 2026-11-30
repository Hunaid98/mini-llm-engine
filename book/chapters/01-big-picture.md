# How LLM serving works: the big picture

Before the code, this chapter is the map: what an inference engine has to do, where the time goes, and which
part of mini-llm-engine handles each job.

## What "serving an LLM" means

A user sends a conversation. The server must return the model's reply, ideally **streamed** token by token,
while many other users do the same at the same time. Inside, three things happen:

```
"Explain KV caching"  ──►  tokenizer  ──►  [128000, 128006, 882, ...]      text → token ids
                                                   │
                              ┌────────────────────▼────────────────────┐
                              │  PREFILL: run the whole prompt once      │  compute-bound
                              │  → K/V of every prompt token, cached     │  decides TTFT
                              │  → logits of the last token → token #1   │
                              └────────────────────┬────────────────────┘
                                                   │
                              ┌────────────────────▼────────────────────┐
                              │  DECODE: one token per step              │  memory-bound
                              │  feed the newest token only, read all    │  decides tok/s
                              │  cached K/V, sample the next token       │
                              │  repeat until <|eot_id|> or max_tokens   │
                              └────────────────────┬────────────────────┘
                                                   │
token ids ──► detokenizer ──► "KV caching stores ..."   streamed back as it is produced
```

## Two phases with opposite characters

| | Prefill | Decode |
|---|---|---|
| Tokens per step | the whole prompt (hundreds or thousands) | 1 per request |
| Bottleneck | **compute**: big matrix multiplies | **memory bandwidth**: reading all weights |
| User-visible metric | **TTFT**, time to first token | **tokens/sec**, how fast text flows |
| What helps | fused attention, prefix caching | KV cache, batching, quantization |

## The decode ceiling: the most important number

Each decode step must read **every weight once** from memory:

```
Llama 3.2 1B in bf16 = 2.47 GB of weights
M4 memory bandwidth   ≈ 120 GB/s
ceiling               ≈ 120 / 2.47 ≈ 48 tokens/sec for ONE request
```

No software trick can make a single request decode faster than this on this machine. Our engine reaches 38 tok/s
(78% of the ceiling, the same as mlx-lm). Everything beyond that comes from doing **more useful work per weight
read**:

- **Batching** (Phase 5): 32 users' tokens share one read of the weights, so the GPU produces 32 tokens for roughly the cost of one.
- **Quantization** (Phase 9): 4-bit weights are ~4× smaller, so each read is ~4× cheaper.
- **Prefix caching** (Phase 7): don't recompute what's already known.

## The memory that limits how many users fit: the KV cache

Every token of every active conversation keeps its keys and values in every layer:

```
16 layers × 2 (K and V) × 8 KV heads × 64 dims × 2 bytes = 32 KB per token   (Llama 3.2 1B)
```

A 4,000-token conversation needs 128 MB, and 32 of them need 4 GB, more than the model itself. **Managing KV
memory is the central job of a serving engine.** That's what the paged cache (Phase 6) and prefix caching
(Phase 7) are about.

## The architecture of mini-llm-engine

```
  OpenAI client / curl
         │  HTTP + Server-Sent Events
┌────────▼─────────────────────────────────────────────────────────────┐
│ server/api.py       FastAPI handlers (asyncio)                        │
│   tokenize → inbox ──────► ENGINE THREAD (owns the GPU)               │
│   ◄── token ids ◄───────── loop: drain inbox, engine.step()           │
│   detokenize → SSE                                                    │
└────────┬─────────────────────────────────────────────────────────────┘
┌────────▼──────────────── engine/engine.py: LLMEngine ────────────────┐
│ step():  batch = scheduler.schedule()                                 │
│          logits = model.forward_paged(batch)   one pass, all requests │
│          tokens = sample(logits)               per-request params     │
│          update requests, finish, free blocks                         │
├──────────────────────┬──────────────────────┬────────────────────────┤
│ engine/scheduler.py  │ engine/kv_cache.py   │ engine/sampler.py      │
│ who runs this step:  │ block pool, block    │ greedy, temperature,   │
│ decode first, then   │ tables, allocator,   │ top-k, top-p           │
│ chunked prefill,     │ prefix-cache hashes, │                        │
│ admission, preempt   │ ref counts, LRU      │                        │
├──────────────────────┴──────────────────────┴────────────────────────┤
│ engine/model.py  Llama: embedding → 16 × [RMSNorm, attention, MLP]    │
│ engine/paged_attention.py  our Metal kernel: attention over blocks    │
│ engine/loader.py  safetensors → model (bf16 or 4-bit)                 │
└──────────────────────────────────────────────────────────────────────┘
                              MLX → Metal → Apple GPU
```

## The journey in numbers

All measured on the same MacBook Air M4 with Llama 3.2 1B:

| Stage | Result |
|---|---|
| Phase 1: our model, no cache | 10.5 tok/s for one request |
| Phase 3: KV cache | 31.4 tok/s (5.2×) |
| Phase 4: fused kernels + async decode | 38.3 tok/s, matching mlx-lm (38.0) |
| Phase 5: continuous batching, 32 requests | 241–266 tok/s total |
| Phase 6: paged cache + our kernel, 64 requests | 306 tok/s total |
| Phase 7: prefix caching, shared 1,000-token prompt | 62 → 292 tok/s, TTFT 15.3 s → 1.9 s |
| Phase 8: over HTTP, 32 concurrent clients | 433 tok/s total |
