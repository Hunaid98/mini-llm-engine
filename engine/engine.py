"""Ties model, cache, sampler and scheduler together behind one generate() API.

Engine     (Phases 2-4): one request at a time - prefill, then async decode with a KV cache.
LLMEngine  (Phase 5):    many requests at once - continuous batching via engine/scheduler.py.

    uv run python -m engine.engine "Explain what a KV cache is in two sentences."
    uv run python -m engine.engine "Write a haiku about GPUs" --temperature 0.8 --top-p 0.9 --seed 1
"""
import argparse
import time
from dataclasses import dataclass, field
from typing import Iterator, Optional

import mlx.core as mx

from engine.kv_cache import PagedKVCache, make_cache
from engine.loader import load_model
from engine.sampler import SamplingParams, sample
from engine.scheduler import Request, Scheduler, Status

# Llama 3 ends a turn with one of these:
#   128001 <|end_of_text|>   128008 <|eom_id|>   128009 <|eot_id|> (end of turn, the usual one)
LLAMA3_STOP_IDS = {128001, 128008, 128009}


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int
    generated_tokens: int
    finish_reason: str            # "stop" (end token) or "length" (hit max_tokens)
    ttft_s: float                 # time to first token (prompt processing + 1st step)
    total_s: float
    token_ids: list[int] = field(default_factory=list)

    @property
    def decode_tok_per_s(self) -> float:
        """Speed after the first token - the 'generation tokens/sec' mlx-lm reports."""
        n = self.generated_tokens - 1
        return n / (self.total_s - self.ttft_s) if n > 0 else 0.0


class Engine:
    def __init__(self, model_path: str = "models/Llama-3.2-1B-Instruct"):
        self.model, self.tokenizer = load_model(model_path)
        self.stop_ids = set(LLAMA3_STOP_IDS)
        if self.tokenizer.eos_token_id is not None:
            self.stop_ids.add(self.tokenizer.eos_token_id)

    # -- tokenization -------------------------------------------------------
    def encode_chat(self, messages: list[dict]) -> list[int]:
        """Chat messages -> token ids, using the model's own chat template.

        tokenize=False then encode(add_special_tokens=False): the template
        already contains <|begin_of_text|>, so letting encode() add it again
        would give a double BOS. (Same recipe that matched tokens.npy in Phase 1.)
        """
        text = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return self.tokenizer.encode(text, add_special_tokens=False)

    # -- the loop -----------------------------------------------------------
    def generate_tokens(self, prompt_ids: list[int], params: SamplingParams,
                        use_cache: bool = True) -> Iterator[int]:
        """Yield generated token ids one at a time. Stops at an end token
        (which is not yielded) or after params.max_tokens.

        use_cache=True (Phase 3):
            prefill: the whole prompt once -> fills the KV cache, gives the 1st token
            decode:  each step feeds ONLY the newest token; earlier K/V come from the cache
        use_cache=False (Phase 2 behaviour, kept for comparison):
            the whole sequence goes through the model every step
        """
        key = mx.random.key(params.seed if params.seed is not None else time.time_ns() % 2**32)

        if not use_cache:                                      # Phase 2 reference loop, synchronous
            ids = list(prompt_ids)
            for _ in range(params.max_tokens):
                logits = self.model(mx.array(ids)[None], last_only=True)
                key, step_key = mx.random.split(key)
                next_id = sample(logits[:, -1, :], params, key=step_key).item()
                if next_id in self.stop_ids:
                    return
                ids.append(next_id)
                yield next_id
            return

        cache = make_cache(self.model.args.num_hidden_layers)

        def step(tokens: mx.array) -> mx.array:
            """Describe one forward + sample. MLX is lazy: nothing runs until evaluated."""
            nonlocal key
            logits = self.model(tokens, cache, last_only=True)                 # (1, 1, vocab)
            key, step_key = mx.random.split(key)                               # fresh randomness each step
            return sample(logits[:, -1, :], params, key=step_key)              # (1,) lazy token id

        # Async decode (Phase 4): queue step n+1 on the GPU BEFORE reading token n,
        # so Python builds the next graph while the GPU is still computing.
        y = step(mx.array(prompt_ids)[None])                   # prefill: the whole prompt
        mx.async_eval(y)
        for i in range(params.max_tokens):
            if i + 1 < params.max_tokens:
                nxt = step(y[None])                            # decode: input = the token being computed
                mx.async_eval(nxt)
            tok = y.item()                                     # wait for token n (step n+1 already queued)
            if tok in self.stop_ids:
                return                                         # the queued extra step is simply dropped
            yield tok
            y = nxt

    def stream(self, messages: list[dict], params: SamplingParams) -> Iterator[str]:
        """Yield text pieces as they are generated (for printing / Phase 8 streaming).

        Why not decode each token alone? One character can span several tokens
        (emoji, many non-English letters are 2-4 byte pieces). Decoding a half
        character gives the replacement char '�'. So: decode everything so
        far and emit only the new part, holding back while the end is incomplete.
        """
        out_ids: list[int] = []
        printed = ""
        for tok in self.generate_tokens(self.encode_chat(messages), params):
            out_ids.append(tok)
            text = self.tokenizer.decode(out_ids)
            if text.endswith("�"):
                continue                                       # wait for the rest of the character
            yield text[len(printed):]
            printed = text

    def generate(self, messages: list[dict], params: SamplingParams,
                 use_cache: bool = True) -> GenerationResult:
        """Run to completion and return the text plus timing stats."""
        prompt_ids = self.encode_chat(messages)
        out_ids: list[int] = []
        start = time.perf_counter()
        ttft = 0.0
        for tok in self.generate_tokens(prompt_ids, params, use_cache):
            if not out_ids:
                ttft = time.perf_counter() - start
            out_ids.append(tok)
        total = time.perf_counter() - start
        return GenerationResult(
            text=self.tokenizer.decode(out_ids),
            prompt_tokens=len(prompt_ids),
            generated_tokens=len(out_ids),
            finish_reason="length" if len(out_ids) >= params.max_tokens else "stop",
            ttft_s=ttft,
            total_s=total,
            token_ids=out_ids,
        )


@dataclass
class StepOutput:
    request_id: int
    new_token: Optional[int]       # None if this step only prefilled part of the prompt
    finished: bool
    finish_reason: Optional[str]


class LLMEngine(Engine):
    """Phase 5: many requests at once with continuous batching.

        eng = LLMEngine(max_num_seqs=8)
        r1 = eng.add_request(messages_1, params)
        r2 = eng.add_request(messages_2, params)
        while eng.has_unfinished():
            for out in eng.step(): ...          # requests can be added between steps

    One step = one forward pass over all active requests (see Scheduler).
    """

    def __init__(self, model_path: str = "models/Llama-3.2-1B-Instruct", max_num_seqs: int = 32,
                 max_num_batched_tokens: int = 512, static: bool = False,
                 paged: bool = True, kv_cache_gb: float = 2.0, block_size: int = 16,
                 prefix_caching: bool = True):
        super().__init__(model_path)
        # Phase 6: one preallocated block pool for all requests (paged=False: Phase 5 caches)
        # Phase 7: prefix_caching shares identical prompt prefixes between requests
        self.kv_cache = (PagedKVCache.from_memory(self.model.args, kv_cache_gb, block_size, prefix_caching)
                         if paged else None)
        self.configure(max_num_seqs, max_num_batched_tokens, static)
        self.requests: dict[int, Request] = {}

    def configure(self, max_num_seqs: int, max_num_batched_tokens: int = 512, static: bool = False):
        """(Re)create the scheduler - e.g. to benchmark different settings on one loaded model."""
        self.scheduler = self.scheduler_cls(self.model.args.num_hidden_layers, max_num_seqs,
                                            max_num_batched_tokens, static, self.kv_cache)

    scheduler_cls = Scheduler

    def add_request(self, prompt: list[dict] | list[int], params: SamplingParams) -> int:
        """prompt: chat messages, or already-tokenized ids."""
        ids = self.encode_chat(prompt) if prompt and isinstance(prompt[0], dict) else list(prompt)
        req = Request(ids, params)
        self.requests[req.request_id] = req
        self.scheduler.add(req)
        return req.request_id

    def has_unfinished(self) -> bool:
        return self.scheduler.has_unfinished()

    def abort_request(self, request_id: int):
        r = self.requests.get(request_id)
        if r is not None and r.status != Status.FINISHED:
            self.scheduler.abort(r)

    def stats(self) -> dict:
        """Live numbers for the server's /metrics endpoint."""
        s = self.scheduler
        out = {"running": len(s.running), "waiting": len(s.waiting), "preemptions": s.num_preemptions}
        if self.kv_cache is not None:
            al = self.kv_cache.allocator
            out |= {"kv_blocks_total": al.num_blocks, "kv_blocks_free": al.num_free,
                    "kv_usage": round(1 - al.num_free / al.num_blocks, 4)}
            if self.kv_cache.prefix_caching:
                out |= {"prefix_cache_hit_rate": round(al.hits / al.queries, 4) if al.queries else 0.0,
                        "prefix_cache_evictions": al.evictions}
        return out

    def step(self) -> list[StepOutput]:
        batch = self.scheduler.schedule()
        if not batch:
            return []

        # ONE forward pass for every scheduled request: (N, vocab)
        chunks = [it.chunk for it in batch]
        if self.kv_cache is not None:
            logits = self.model.forward_paged(chunks, [it.request.num_cached for it in batch],
                                              [it.request.block_table for it in batch], self.kv_cache)
        else:
            logits = self.model.forward_batch(chunks, [it.request.caches for it in batch])

        # Sample only where a token is due (decode, or the last chunk of a prompt).
        due = [i for i, it in enumerate(batch) if it.samples]
        new_tokens = self._sample(logits, due, [batch[i].request for i in due]) if due else []
        tok_of = dict(zip(due, new_tokens))

        now = time.perf_counter()
        outputs = []
        for i, it in enumerate(batch):
            r = it.request
            r.num_cached += len(it.chunk)                        # these tokens' K/V are now cached
            self.scheduler.on_tokens_cached(r)                   # Phase 7 hook: register full blocks
            if not it.samples:                                   # mid-prompt chunk: nothing to emit
                outputs.append(StepOutput(r.request_id, None, False, None))
                continue
            tok = tok_of[i]
            if r.first_token_t is None:
                r.first_token_t = now
            if tok in self.stop_ids:
                self.scheduler.finish(r, "stop")                 # end token is not part of the text
                outputs.append(StepOutput(r.request_id, None, True, "stop"))
                continue
            r.output_ids.append(tok)
            done = len(r.output_ids) >= r.params.max_tokens
            if done:
                self.scheduler.finish(r, "length")
            outputs.append(StepOutput(r.request_id, tok, done, "length" if done else None))
        return outputs

    def _sample(self, logits: mx.array, rows: list[int], reqs: list[Request]) -> list[int]:
        """logits: (N, vocab) for the whole batch; rows[i] is reqs[i]'s row.
        Each request has its own sampling params and random stream."""
        if all(r.params.temperature == 0 for r in reqs):
            toks = mx.argmax(logits[mx.array(rows)], axis=-1)    # all greedy: one op for everyone
        else:
            parts = []
            for row, r in zip(rows, reqs):
                r.key, step_key = mx.random.split(r.key)
                parts.append(sample(logits[row: row + 1], r.params, key=step_key))
            toks = mx.concatenate(parts)
        return toks.tolist()                                     # ONE sync for the whole batch

    def generate_batch(self, prompts: list, params: SamplingParams | list[SamplingParams]) -> list[GenerationResult]:
        """Convenience: submit everything, run to completion, return results in order."""
        plist = params if isinstance(params, list) else [params] * len(prompts)
        ids = [self.add_request(p, sp) for p, sp in zip(prompts, plist)]
        while self.has_unfinished():
            self.step()
        out = []
        for rid in ids:
            r = self.requests.pop(rid)
            out.append(GenerationResult(
                text=self.tokenizer.decode(r.output_ids), prompt_tokens=len(r.prompt_ids),
                generated_tokens=len(r.output_ids), finish_reason=r.finish_reason,
                ttft_s=(r.first_token_t or r.finish_t) - r.arrival_t, total_s=r.finish_t - r.arrival_t,
                token_ids=r.output_ids))
        return out


def main():
    ap = argparse.ArgumentParser(description="Generate text with mini-llm-engine")
    ap.add_argument("prompt", nargs="?", default="Explain what a KV cache is in two sentences.")
    ap.add_argument("--model", default="models/Llama-3.2-1B-Instruct")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()

    engine = Engine(a.model)
    params = SamplingParams(temperature=a.temperature, top_k=a.top_k, top_p=a.top_p,
                            max_tokens=a.max_tokens, seed=a.seed)
    messages = [{"role": "user", "content": a.prompt}]

    prompt_len = len(engine.encode_chat(messages))
    start = time.perf_counter()
    first = None
    n = 0
    for piece in engine.stream(messages, params):
        if first is None:
            first = time.perf_counter() - start
        print(piece, end="", flush=True)
        n += 1
    total = time.perf_counter() - start
    print("\n" + "-" * 60)
    print(f"prompt tokens: {prompt_len} | output pieces: {n} | TTFT: {(first or 0) * 1000:.0f} ms | "
          f"total: {total:.2f}s | ~{n / total:.1f} pieces/s")


if __name__ == "__main__":
    main()
