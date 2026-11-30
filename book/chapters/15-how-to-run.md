# How to run everything

All commands run from the project folder.

## Setup (once)

```bash
./setup.sh                       # uv, Python 3.12, dependencies, GPU check
uv run hf auth login             # Hugging Face token (Llama is gated)
./download_model.sh              # Llama 3.2 1B Instruct into models/
uv run python bench/baseline.py  # mlx-lm speed + reference logits
uv sync --group server           # FastAPI, uvicorn, openai (for Phase 8)
```

## Generate text

```bash
uv run python -m engine.engine "Explain what a KV cache is in two sentences."
uv run python -m engine.engine "Write a haiku about GPUs" --temperature 0.8 --top-p 0.9 --seed 1
```

## Run the server

```bash
uv run --group server python -m server.api                # http://127.0.0.1:8000/v1
uv run --group server python -m server.api --max-num-seqs 64 --kv-cache-gb 3
```

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"What is a KV cache?"}],"max_tokens":100}'
curl -N http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Write a haiku"}],"stream":true}'
curl http://127.0.0.1:8000/metrics
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
for chunk in client.chat.completions.create(model="llama-3.2-1b-instruct", stream=True,
        messages=[{"role": "user", "content": "Explain continuous batching"}]):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

## Tests (correctness)

| Command | Checks |
|---|---|
| `uv run python bench/check_logits.py` | Model vs mlx-lm reference, both code paths |
| `uv run python bench/check_sampler.py` | Sampling math on known distributions |
| `uv run python bench/check_kv_cache.py` | Cache == no cache (fp32 strict) |
| `uv run python bench/check_batch.py` | Batched == alone |
| `uv run python bench/check_paged.py` | Paged cache == alone, block reuse |
| `uv run python bench/check_scheduler.py` | Engine outputs == alone, incl. preemption |
| `uv run python bench/check_prefix_cache.py` | Prefix caching: identical outputs, real hits, eviction |
| `uv run --group server python bench/check_server.py` | Server via the official OpenAI client |

## Benchmarks (speed)

| Command | Measures |
|---|---|
| `uv run python bench/benchmark.py --label NAME --compare OLD` | One request: TTFT, tok/s, memory vs mlx-lm |
| `uv run python bench/gap_analysis.py` | Where time goes vs mlx-lm, one change at a time |
| `uv run python bench/benchmark_batch.py` | Sequential vs static vs continuous vs paged |
| `uv run python bench/benchmark_prefix.py` | Prefix caching on vs off |
| `uv run --group server python bench/load_test.py --concurrency 1 8 32` | Any OpenAI-compatible server under load |

## Rebuild this book

```bash
uv run --no-project --with reportlab --with fonttools python book/build_book.py
```
