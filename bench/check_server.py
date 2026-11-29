"""Phase 8 test: the server, driven by the official OpenAI Python client.

Starts `python -m server.api` on a free port, then checks: model list, streaming ==
non-streaming, 16 concurrent clients, stop strings, seeds, usage, prefix-cache hits,
a client disconnecting mid-stream (its KV blocks must be freed), and bad input -> 400.
Run:  uv run python bench/check_server.py
"""
import asyncio
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx2 as httpx   # the HTTP library the openai client itself uses
from openai import AsyncOpenAI, BadRequestError, OpenAI

ROOT = Path(__file__).resolve().parent.parent
failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
server = subprocess.Popen([sys.executable, "-m", "server.api", "--port", str(port)], cwd=ROOT,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
base = f"http://127.0.0.1:{port}"
for _ in range(120):
    try:
        if httpx.get(f"{base}/health").status_code == 200:
            break
    except httpx.TransportError:
        time.sleep(0.5)

try:
    client = OpenAI(base_url=f"{base}/v1", api_key="unused")
    model = client.models.list().data[0].id
    check("GET /v1/models", model == "llama-3.2-1b-instruct", model)

    msgs = [{"role": "user", "content": "Explain what a KV cache is in two sentences."}]
    # Warm-up: puts this prompt's blocks in the prefix cache, so the two requests compared
    # below take the SAME computation path. (Cached vs uncached prefill rounds differently
    # in bf16 and flipped a near-tie here: ' (' vs ',' with logits 0.125 apart.)
    client.chat.completions.create(model=model, messages=msgs, temperature=0, max_tokens=1)
    full = client.chat.completions.create(model=model, messages=msgs, temperature=0, max_tokens=60)
    parts, finish, usage = [], None, None
    for ch in client.chat.completions.create(model=model, messages=msgs, temperature=0, max_tokens=60,
                                             stream=True, stream_options={"include_usage": True}):
        if ch.choices:
            parts.append(ch.choices[0].delta.content or "")
            finish = ch.choices[0].finish_reason or finish
        if ch.usage:
            usage = ch.usage
    check("streaming text == non-streaming text (greedy)", "".join(parts) == full.choices[0].message.content,
          repr(full.choices[0].message.content[:60]))
    check("usage reported (non-streaming and include_usage)",
          full.usage.completion_tokens > 0 and usage is not None and usage.completion_tokens == full.usage.completion_tokens,
          f"prompt {full.usage.prompt_tokens}, completion {full.usage.completion_tokens}")
    check("finish_reason", finish in ("stop", "length"), finish)

    # 16 concurrent streaming clients
    async def many(n):
        ac = AsyncOpenAI(base_url=f"{base}/v1", api_key="unused")
        peak = 0

        async def one(i):
            text = ""
            async for ch in await ac.chat.completions.create(
                    model=model, messages=[{"role": "user", "content": f"Write a fun fact about the number {i}."}],
                    temperature=0.7, seed=i, max_tokens=48, stream=True):
                if ch.choices:
                    text += ch.choices[0].delta.content or ""
            return text

        async def watch():
            nonlocal peak
            async with httpx.AsyncClient() as h:
                while True:
                    peak = max(peak, (await h.get(f"{base}/metrics")).json()["running"])
                    await asyncio.sleep(0.05)

        w = asyncio.create_task(watch())
        t0 = time.perf_counter()
        texts = await asyncio.gather(*(one(i) for i in range(n)))
        w.cancel()
        return texts, time.perf_counter() - t0, peak

    texts, dt, peak = asyncio.run(many(16))
    check("16 concurrent streams all complete", all(len(t) > 10 for t in texts),
          f"{dt:.1f}s, up to {peak} requests batched together")
    check("requests were really batched", peak >= 8, f"peak running = {peak}")

    stop = client.chat.completions.create(model=model, temperature=0, max_tokens=40, stop=[","],
                                          messages=[{"role": "user", "content": "Count from 1 to 10, separated by commas."}])
    check("stop string cuts the output", "," not in stop.choices[0].message.content
          and stop.choices[0].finish_reason == "stop", repr(stop.choices[0].message.content))

    a = client.chat.completions.create(model=model, messages=msgs, temperature=0.9, seed=7, max_tokens=30)
    b = client.chat.completions.create(model=model, messages=msgs, temperature=0.9, seed=7, max_tokens=30)
    check("same seed -> same text", a.choices[0].message.content == b.choices[0].message.content)

    system = [{"role": "system", "content": "You are a pirate. Answer every question like a pirate would, "
               "with lots of nautical words, and keep every answer under twenty words please."}]
    client.chat.completions.create(model=model, messages=system + [{"role": "user", "content": "Hi!"}], max_tokens=5)
    second = client.chat.completions.create(model=model, max_tokens=5,
                                            messages=system + [{"role": "user", "content": "How are you?"}])
    cached = second.usage.prompt_tokens_details.cached_tokens
    check("prefix cache: second request reports cached prompt tokens", cached >= 32,
          f"{cached} of {second.usage.prompt_tokens} prompt tokens cached")

    # disconnect mid-stream: the server must abort the request and free its blocks
    total = httpx.get(f"{base}/metrics").json()["kv_blocks_total"]
    with httpx.stream("POST", f"{base}/v1/chat/completions", timeout=60, json={
            "messages": [{"role": "user", "content": "Write a very long story about a dragon."}],
            "max_tokens": 2000, "temperature": 0, "stream": True}) as r:
        for i, _ in enumerate(r.iter_lines()):
            if i == 20:
                break                                      # hang up after a few tokens
    for _ in range(50):
        m = httpx.get(f"{base}/metrics").json()
        if m["running"] == 0 and m["kv_blocks_free"] == total:
            break
        time.sleep(0.1)
    check("client disconnect -> request aborted, all KV blocks free",
          m["running"] == 0 and m["kv_blocks_free"] == total, f"running={m['running']}, free {m['kv_blocks_free']}/{total}")

    try:
        client.chat.completions.create(model=model, messages=msgs, top_p=1.5)
        bad = False
    except BadRequestError:
        bad = True
    check("invalid parameter -> HTTP 400", bad)
finally:
    server.terminate()
    server.wait()

print(f"\n{'ALL PASSED' if failures == 0 else f'{failures} FAILED'}")
sys.exit(1 if failures else 0)
