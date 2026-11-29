"""Phase 8: FastAPI server with an OpenAI-compatible /v1/chat/completions endpoint and streaming.

    uv run python -m server.api                       # http://localhost:8000
    uv run python -m server.api --port 8000 --max-num-seqs 32 --kv-cache-gb 2

Works with any OpenAI client:
    from openai import OpenAI
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
    client.chat.completions.create(model="llama-3.2-1b-instruct", messages=[...], stream=True)

Architecture:
    HTTP handlers (asyncio, many at once)          engine thread (one, owns the GPU)
    ─────────────────────────────────────          ─────────────────────────────────
    POST /v1/chat/completions                       loop:
      tokenize, put ("add", ...) in inbox  ──────►    drain inbox (add / abort)
      await token ids from its own queue   ◄──────    outs = engine.step()   ← continuous batching
      detokenize incrementally, stream SSE            push each new token to its request's queue
    client disconnects / stop string matches
      put ("abort", id) in inbox           ──────►    scheduler.abort() frees its KV blocks
MLX and the scheduler are only ever touched from the engine thread.
Explanation: notes/08-server.md
"""
import argparse
import asyncio
import json
import queue
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from engine.engine import LLMEngine
from engine.sampler import SamplingParams


# ---------------------------------------------------------------------------
# OpenAI request schema (the fields we support)
# ---------------------------------------------------------------------------
class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: Optional[str] = None
    messages: list[Message]
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None      # newer name for max_tokens
    temperature: float = 1.0                          # OpenAI's default
    top_p: float = 1.0
    top_k: int = 0                                    # extension (vLLM also accepts it)
    seed: Optional[int] = None
    stop: Optional[str | list[str]] = None
    stream: bool = False
    stream_options: Optional[dict] = None             # {"include_usage": true}


# ---------------------------------------------------------------------------
# Engine thread
# ---------------------------------------------------------------------------
@dataclass
class Stream:
    """Connects one HTTP request to the engine thread."""
    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue = field(default_factory=asyncio.Queue)

    def push(self, item):                             # called from the engine thread
        self.loop.call_soon_threadsafe(self.queue.put_nowait, item)


class EngineThread:
    """Owns the engine. The engine is BUILT inside this thread: MLX arrays belong to
    the thread (stream) that created them, so the model, the KV pool and every lazy
    array must come from the thread that will evaluate them."""

    def __init__(self, make_engine):
        self.inbox: queue.Queue = queue.Queue()
        self.streams: dict[int, Stream] = {}
        self.ids: dict[str, int] = {}                 # our request key -> engine request id
        self.tokens_generated = 0
        self.engine: Optional[LLMEngine] = None
        ready = threading.Event()
        threading.Thread(target=self._run, args=(make_engine, ready), daemon=True, name="engine").start()
        ready.wait()

    def add(self, key: str, prompt_ids: list[int], params: SamplingParams, stream: Stream):
        self.inbox.put(("add", key, prompt_ids, params, stream))

    def abort(self, key: str):
        self.inbox.put(("abort", key))

    def _drain(self, block: bool):
        try:
            item = self.inbox.get(timeout=0.5 if block else 0)
        except queue.Empty:
            return
        while True:
            if item[0] == "add":
                _, key, ids, params, stream = item
                rid = self.engine.add_request(ids, params)
                self.ids[key] = rid
                self.streams[rid] = stream
            elif item[0] == "abort":
                rid = self.ids.pop(item[1], None)
                if rid is not None:
                    self.engine.abort_request(rid)
                    self.streams.pop(rid, None)
                    self.engine.requests.pop(rid, None)
            try:
                item = self.inbox.get_nowait()
            except queue.Empty:
                return

    def _run(self, make_engine, ready: threading.Event):
        self.engine = make_engine()
        ready.set()
        while True:
            self._drain(block=not self.engine.has_unfinished())   # sleep when idle
            if not self.engine.has_unfinished():
                continue
            try:
                outs = self.engine.step()
            except Exception as e:                      # never leave clients hanging on a dead thread
                traceback.print_exc()
                for rid, stream in list(self.streams.items()):
                    stream.push(("error", f"{type(e).__name__}: {e}"))
                    self.engine.abort_request(rid)
                    self.engine.requests.pop(rid, None)
                self.streams.clear()
                continue
            for out in outs:
                stream = self.streams.get(out.request_id)
                if stream is None:
                    continue
                if out.new_token is not None:
                    self.tokens_generated += 1
                    stream.push(("token", out.new_token))
                if out.finished:
                    r = self.engine.requests.pop(out.request_id)
                    self.streams.pop(out.request_id, None)
                    stream.push(("done", out.finish_reason, len(r.prompt_ids), len(r.output_ids),
                                 r.num_prefix_hit))


# ---------------------------------------------------------------------------
# Incremental detokenization
# ---------------------------------------------------------------------------
class Detokenizer:
    """Turns a growing list of token ids into text deltas.

    Decoding token by token breaks characters that span several tokens, and
    re-decoding everything each time is O(n^2). The trick (TGI / vLLM): decode a
    small window twice - with and without the newest tokens - and emit the difference.
    Hold back while the end is an incomplete character (U+FFFD).
    """

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.ids: list[int] = []
        self.prefix_offset = 0
        self.read_offset = 0

    def add(self, token_id: int) -> str:
        self.ids.append(token_id)
        prefix = self.tok.decode(self.ids[self.prefix_offset: self.read_offset])
        full = self.tok.decode(self.ids[self.prefix_offset:])
        if len(full) > len(prefix) and not full.endswith("�"):
            self.prefix_offset, self.read_offset = self.read_offset, len(self.ids)
            return full[len(prefix):]
        return ""


# ---------------------------------------------------------------------------
# The API
# ---------------------------------------------------------------------------
def create_app(make_engine, model_name: str) -> FastAPI:
    """make_engine: a function returning an LLMEngine (called inside the engine thread)."""
    app = FastAPI(title="mini-llm-engine")
    worker = EngineThread(make_engine)
    engine = worker.engine                            # handlers only use its tokenizer and stats
    started = time.time()

    def to_params(req: ChatRequest) -> SamplingParams:
        max_tokens = req.max_completion_tokens or req.max_tokens or 512
        try:
            return SamplingParams(temperature=req.temperature, top_k=req.top_k, top_p=req.top_p,
                                  max_tokens=max_tokens, seed=req.seed)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "created": int(started),
                                            "owned_by": "mini-llm-engine"}]}

    @app.get("/metrics")
    def metrics():
        return {"uptime_s": round(time.time() - started, 1), "tokens_generated": worker.tokens_generated,
                **engine.stats()}

    @app.post("/v1/chat/completions")
    async def chat(req: ChatRequest, http: Request):
        params = to_params(req)
        prompt_ids = engine.encode_chat([m.model_dump() for m in req.messages])
        stops = [req.stop] if isinstance(req.stop, str) else (req.stop or [])
        key = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        stream = Stream(asyncio.get_running_loop())
        worker.add(key, prompt_ids, params, stream)

        async def events():
            """Yields ("delta", text) ... then ("done", finish_reason, usage)."""
            detok = Detokenizer(engine.tokenizer)
            text = ""
            try:
                while True:
                    item = await stream.queue.get()
                    if item[0] == "token":
                        delta = detok.add(item[1])
                        if not delta:
                            continue
                        if stops:                                   # stop strings: cut and end early
                            new_text = text + delta
                            hit = min((i for i in (new_text.find(s) for s in stops) if i >= 0), default=-1)
                            if hit >= 0:
                                worker.abort(key)
                                if hit > len(text):
                                    yield ("delta", new_text[len(text): hit])
                                yield ("done", "stop", {"prompt_tokens": len(prompt_ids),
                                                        "completion_tokens": len(detok.ids),
                                                        "total_tokens": len(prompt_ids) + len(detok.ids)})
                                return
                        text += delta
                        yield ("delta", delta)
                    elif item[0] == "error":
                        raise HTTPException(status_code=500, detail=item[1])
                    else:
                        _, reason, n_prompt, n_out, n_cached = item
                        yield ("done", reason, {"prompt_tokens": n_prompt, "completion_tokens": n_out,
                                                "total_tokens": n_prompt + n_out,
                                                "prompt_tokens_details": {"cached_tokens": n_cached}})
                        return
            finally:
                pass

        def chunk(delta: dict, finish=None, usage=None) -> str:
            body = {"id": key, "object": "chat.completion.chunk", "created": created, "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if usage is not None:
                body = {**body, "choices": [], "usage": usage}
            return f"data: {json.dumps(body)}\n\n"

        if req.stream:
            include_usage = bool(req.stream_options and req.stream_options.get("include_usage"))

            async def sse():
                yield chunk({"role": "assistant", "content": ""})
                try:
                    async for ev in events():
                        if await http.is_disconnected():            # client went away: free the GPU slot
                            worker.abort(key)
                            return
                        if ev[0] == "delta":
                            yield chunk({"content": ev[1]})
                        else:
                            yield chunk({}, finish=ev[1])
                            if include_usage:
                                yield chunk({}, usage=ev[2])
                    yield "data: [DONE]\n\n"
                except asyncio.CancelledError:
                    worker.abort(key)
                    raise

            return StreamingResponse(sse(), media_type="text/event-stream")

        parts, finish, usage = [], None, None
        try:
            async for ev in events():
                if ev[0] == "delta":
                    parts.append(ev[1])
                else:
                    finish, usage = ev[1], ev[2]
        except asyncio.CancelledError:
            worker.abort(key)
            raise
        return JSONResponse({
            "id": key, "object": "chat.completion", "created": created, "model": model_name,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(parts)},
                         "finish_reason": finish}],
            "usage": usage,
        })

    app.state.engine = engine
    return app


def main():
    ap = argparse.ArgumentParser(description="mini-llm-engine OpenAI-compatible server")
    ap.add_argument("--model", default="models/Llama-3.2-1B-Instruct")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument("--max-num-batched-tokens", type=int, default=512)
    ap.add_argument("--kv-cache-gb", type=float, default=2.0)
    ap.add_argument("--no-prefix-caching", action="store_true")
    a = ap.parse_args()

    def make_engine():
        return LLMEngine(a.model, max_num_seqs=a.max_num_seqs, max_num_batched_tokens=a.max_num_batched_tokens,
                         kv_cache_gb=a.kv_cache_gb, prefix_caching=not a.no_prefix_caching)

    name = Path(a.model).name.lower()
    app = create_app(make_engine, name)
    kv = app.state.engine.kv_cache
    print(f"Serving {name} on http://{a.host}:{a.port}/v1  ({kv.num_blocks} KV blocks = {kv.num_blocks * 16:,} tokens)", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
