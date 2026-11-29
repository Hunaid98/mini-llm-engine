"""Load test for ANY OpenAI-compatible server: ours, or vLLM on a cloud GPU (Phase 10).

Sends streaming chat requests with a fixed number of clients in flight and measures
what users feel:
  TTFT   time to first token
  ITL    inter-token latency (gap between streamed chunks)
  tok/s  total output tokens per second across all clients

    # our server (start it first: uv run --group server python -m server.api)
    uv run --group server python bench/load_test.py --concurrency 1 8 32
    # vLLM or any other OpenAI-compatible endpoint
    uv run --group server python bench/load_test.py --base-url http://GPU_HOST:8000/v1 \
        --model meta-llama/Llama-3.2-1B-Instruct --concurrency 1 8 32 128
"""
import argparse
import asyncio
import json
import random
import time
from pathlib import Path

import numpy as np
from openai import AsyncOpenAI

TOPICS = ["the ocean", "volcanoes", "the history of bread", "black holes", "honeybees", "the Roman empire",
          "electric cars", "coffee", "the moon landing", "jazz music", "rainforests", "chess", "glaciers",
          "the printing press", "octopuses", "solar power"]


def make_requests(n, seed=0):
    rng = random.Random(seed)
    return [f"Write a detailed paragraph about {rng.choice(TOPICS)}, including {rng.randint(2, 5)} "
            f"interesting facts. Request number {i}." for i in range(n)]


async def one(client, model, prompt, max_tokens, results):
    t0 = time.perf_counter()
    first, last, gaps, n = None, None, [], 0
    stream = await client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}], max_tokens=max_tokens,
        temperature=0.7, stream=True, stream_options={"include_usage": True})
    usage_tokens = None
    async for ch in stream:
        if ch.usage:
            usage_tokens = ch.usage.completion_tokens
        if not ch.choices or not ch.choices[0].delta.content:
            continue
        now = time.perf_counter()
        if first is None:
            first = now - t0
        elif last is not None:
            gaps.append(now - last)
        last = now
        n += 1
    results.append(dict(ttft=first, gaps=gaps, tokens=usage_tokens or n, latency=time.perf_counter() - t0))


async def run_level(client, model, prompts, concurrency, max_tokens):
    sem = asyncio.Semaphore(concurrency)
    results = []

    async def guarded(p):
        async with sem:
            await one(client, model, p, max_tokens, results)

    t0 = time.perf_counter()
    await asyncio.gather(*(guarded(p) for p in prompts))
    wall = time.perf_counter() - t0
    ttft = np.array([r["ttft"] for r in results if r["ttft"] is not None])
    gaps = np.concatenate([r["gaps"] for r in results if r["gaps"]] or [np.zeros(1)])
    toks = sum(r["tokens"] for r in results)
    return dict(concurrency=concurrency, requests=len(results), wall_s=wall, out_tok_s=toks / wall,
                ttft_p50=float(np.median(ttft)), ttft_p95=float(np.percentile(ttft, 95)),
                itl_p50_ms=float(np.median(gaps) * 1000), itl_p95_ms=float(np.percentile(gaps, 95) * 1000),
                per_user_tok_s=float(1 / np.median(gaps)) if gaps.any() else 0.0)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default=None, help="default: first model the server lists")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--requests-per-level", type=int, default=None, help="default: max(8, 2 x concurrency)")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--save", help="write results as JSON to this path")
    a = ap.parse_args()

    client = AsyncOpenAI(base_url=a.base_url, api_key="unused", timeout=600)
    model = a.model or (await client.models.list()).data[0].id
    await one(client, model, "Say hi.", 8, [])                                  # warm-up
    print(f"server {a.base_url} | model {model} | {a.max_tokens} max output tokens\n")
    print(f"{'clients':>7} {'requests':>8} {'out tok/s':>9} {'TTFT p50':>9} {'TTFT p95':>9} "
          f"{'ITL p50':>8} {'ITL p95':>8} {'per-user tok/s':>14}")
    print("-" * 80)
    rows = []
    for c in a.concurrency:
        n = a.requests_per_level or max(8, 2 * c)
        r = await run_level(client, model, make_requests(n, seed=c), c, a.max_tokens)
        rows.append(r)
        print(f"{c:>7} {n:>8} {r['out_tok_s']:>9.1f} {r['ttft_p50']:>8.2f}s {r['ttft_p95']:>8.2f}s "
              f"{r['itl_p50_ms']:>6.1f}ms {r['itl_p95_ms']:>6.1f}ms {r['per_user_tok_s']:>14.1f}", flush=True)
    if a.save:
        Path(a.save).write_text(json.dumps({"base_url": a.base_url, "model": model, "rows": rows}, indent=2))
        print(f"\nsaved {a.save}")


if __name__ == "__main__":
    asyncio.run(main())
