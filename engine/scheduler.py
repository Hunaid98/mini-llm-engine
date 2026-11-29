"""Phase 5: continuous batching - requests join and leave the batch every decode step.
Phase 6: paged KV cache - admission by free memory blocks, preemption when full.

Every engine step, the scheduler builds ONE batch:
  1. decode:  every request that finished its prompt gets 1 token      (keeps text flowing)
  2. prefill: the remaining token budget goes to prompts, oldest first,
              cut into chunks if a prompt doesn't fit                  (chunked prefill)
  3. admit:   new requests start as soon as there is room
Finished requests are removed right after the step, so their slot is reused
on the very next step - no waiting for the slowest request in the batch.

A request is simply "tokens fed so far" out of "prompt + output so far":
    all_tokens = prompt_ids + output_ids,   num_cached = how many have K/V in the cache
    next chunk = all_tokens[num_cached : ...]
Prefill (many left), decode (exactly 1 left: the newest output) and resuming
after preemption (start over from 0) are all the same operation.

Limits:
  max_num_seqs            requests active at once
  max_num_batched_tokens  tokens per step; caps how long one step can take
  paged cache (Phase 6)   a request is admitted only if its blocks fit in free memory
Explanation: notes/05-continuous-batching.md, notes/06-paged-kv-cache.md
"""
import itertools
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import mlx.core as mx

from engine.kv_cache import KVCache, PagedKVCache, block_hashes, make_cache
from engine.sampler import SamplingParams


class Status(Enum):
    WAITING = "waiting"        # queued (new, or preempted and waiting to be recomputed)
    RUNNING = "running"        # has K/V in the cache, scheduled every step
    FINISHED = "finished"


_ids = itertools.count()


@dataclass
class Request:
    prompt_ids: list[int]
    params: SamplingParams
    request_id: int = field(default_factory=lambda: next(_ids))
    status: Status = Status.WAITING
    output_ids: list[int] = field(default_factory=list)
    num_cached: int = 0                            # tokens whose K/V are in the cache
    caches: Optional[list[KVCache]] = None         # contiguous mode (Phase 5)
    block_table: list[int] = field(default_factory=list)   # paged mode (Phase 6)
    key: Optional[mx.array] = None                 # per-request random stream (seed)
    finish_reason: Optional[str] = None
    num_preemptions: int = 0
    num_prefix_hit: int = 0                        # Phase 7: prompt tokens reused from the prefix cache
    block_hashes: list = field(default_factory=list)   # Phase 7: chained hash of each full block
    num_registered: int = 0                        # Phase 7: blocks already offered to the prefix cache
    arrival_t: float = field(default_factory=time.perf_counter)
    first_token_t: Optional[float] = None
    finish_t: Optional[float] = None

    @property
    def all_tokens(self) -> list[int]:
        return self.prompt_ids + self.output_ids

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)

    @property
    def remaining(self) -> int:
        """Tokens not yet in the cache. 1 = decoding (just the newest output token)."""
        return self.num_tokens - self.num_cached

    @property
    def is_decoding(self) -> bool:
        return self.status == Status.RUNNING and self.remaining == 1 and self.output_ids != []

    def next_chunk(self, budget: int) -> list[int]:
        n = min(self.remaining, budget)
        return self.all_tokens[self.num_cached: self.num_cached + n]


@dataclass
class ScheduledItem:
    request: Request
    chunk: list[int]
    samples: bool          # True if this step produces a token for the request
                           # (the chunk reaches the end of all_tokens); mid-prompt chunks don't


class Scheduler:
    def __init__(self, num_layers: int, max_num_seqs: int = 8, max_num_batched_tokens: int = 512,
                 static: bool = False, paged_cache: Optional[PagedKVCache] = None):
        self.num_layers = num_layers
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.static = static                # static batching, for comparison (Phase 5)
        self.cache = paged_cache            # None = contiguous per-request caches (Phase 5)
        # Keep a few blocks free when admitting, so running requests can grow
        # without immediately preempting each other (vLLM: watermark).
        self.watermark = max(1, int(0.01 * paged_cache.num_blocks)) if paged_cache else 0
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []     # in admission order (oldest first)
        self.num_preemptions = 0

    def add(self, req: Request):
        self.waiting.append(req)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    # -- memory (paged mode) ------------------------------------------------
    def _blocks_for(self, r: Request, n: int) -> int:
        return self.cache.blocks_needed(r.num_cached, n, len(r.block_table)) if self.cache else 0

    def _allocate(self, r: Request, n: int):
        for _ in range(self._blocks_for(r, n)):
            r.block_table.append(self.cache.allocator.allocate())

    def _free_memory(self, r: Request):
        if self.cache and r.block_table:
            self.cache.allocator.free(r.block_table)
        r.block_table = []
        r.caches = None

    def _preempt(self, r: Request):
        """Out of memory: throw away r's K/V and requeue it at the FRONT.
        It keeps its output so far; when it resumes, prompt + output are recomputed
        (vLLM's "recompute" preemption - simpler than swapping K/V to CPU)."""
        self._free_memory(r)
        r.num_cached = r.num_registered = 0
        r.status = Status.WAITING
        r.num_preemptions += 1
        self.num_preemptions += 1
        self.running.remove(r)
        self.waiting.appendleft(r)

    # -- the per-step decision ---------------------------------------------
    def schedule(self) -> list[ScheduledItem]:
        budget = self.max_num_batched_tokens
        batch: list[ScheduledItem] = []
        scheduled: set[int] = set()

        # 1. decode first (oldest first): 1 token each. If memory is full,
        #    preempt the NEWEST request not yet scheduled this step.
        for r in list(self.running):
            if r.status != Status.RUNNING or not r.is_decoding or budget == 0:
                continue
            while self.cache and self._blocks_for(r, 1) > self.cache.allocator.num_free:
                victims = [v for v in reversed(self.running) if v.request_id not in scheduled]
                victim = victims[0]                       # newest; may be r itself
                self._preempt(victim)
                if victim is r:
                    break
            if r.status != Status.RUNNING:
                continue
            self._allocate(r, 1)
            batch.append(ScheduledItem(r, r.next_chunk(1), samples=True))
            scheduled.add(r.request_id)
            budget -= 1

        # 2. continue prompts that are half-way through prefill
        for r in self.running:
            if r.request_id in scheduled or budget == 0:
                continue
            n = min(r.remaining, budget)
            if self.cache and self._blocks_for(r, n) > self.cache.allocator.num_free:
                continue                                  # wait for memory, don't preempt for prefill
            budget -= self._add_prefill(batch, scheduled, r, budget)

        # 3. admit new (or preempted) requests while there is room
        can_admit = not (self.static and self.running)
        while can_admit and self.waiting and len(self.running) < self.max_num_seqs and budget > 0:
            r = self.waiting[0]
            self.on_admit(r)                              # Phase 7 hook: reuse cached prefix blocks
            n = min(r.remaining, budget)
            if self.cache and self._blocks_for(r, n) + self.watermark > self.cache.allocator.num_free:
                self.on_admit_failed(r)
                break                                     # not enough free memory: try next step
            self.waiting.popleft()
            r.status = Status.RUNNING
            if not self.cache:
                r.caches = make_cache(self.num_layers)
            if r.key is None:
                seed = r.params.seed if r.params.seed is not None else time.time_ns() % 2**32
                r.key = mx.random.key(seed)
            self.running.append(r)
            budget -= self._add_prefill(batch, scheduled, r, budget)
        return batch

    def _add_prefill(self, batch, scheduled, r: Request, budget: int) -> int:
        chunk = r.next_chunk(budget)
        if self.cache:
            self._allocate(r, len(chunk))
        batch.append(ScheduledItem(r, chunk, samples=r.num_cached + len(chunk) == r.num_tokens))
        scheduled.add(r.request_id)
        return len(chunk)

    # -- Phase 7: prefix caching (no-ops unless the pool was built with prefix_caching) --
    @property
    def _prefix(self) -> bool:
        return self.cache is not None and self.cache.prefix_caching

    def _hashes_upto(self, r: Request, n_blocks: int) -> list:
        """r.block_hashes extended to cover the first n_blocks full blocks."""
        if len(r.block_hashes) < n_blocks:
            start = len(r.block_hashes)
            toks = r.all_tokens[: n_blocks * self.cache.block_size]
            r.block_hashes += block_hashes(toks, self.cache.block_size,
                                           r.block_hashes[-1] if r.block_hashes else None, start)
        return r.block_hashes[:n_blocks]

    def on_admit(self, r: Request):
        """Reuse cached blocks for the longest matching prefix of r's tokens.
        At most (num_tokens - 1) tokens are reused: the last one must be computed
        so the model produces logits for the next token."""
        if not self._prefix or r.num_cached or r.block_table:
            return
        max_blocks = (r.num_tokens - 1) // self.cache.block_size
        for h in self._hashes_upto(r, max_blocks):
            b = self.cache.allocator.lookup(h)
            if b is None:
                break                                         # chained hashes: no later block can match
            r.block_table.append(b)
        r.num_cached = r.num_prefix_hit = len(r.block_table) * self.cache.block_size

    def on_admit_failed(self, r: Request):
        """Couldn't admit after all: give the shared blocks back (they stay cached)."""
        if self._prefix and r.block_table:
            self.cache.allocator.free(r.block_table)
            r.block_table = []
            r.num_cached = r.num_prefix_hit = 0

    def on_tokens_cached(self, r: Request):
        """After a step: every block that just became full is registered under its hash,
        so later requests (or this one after preemption) can reuse it."""
        if not self._prefix:
            return
        full = r.num_cached // self.cache.block_size
        if full > r.num_registered:
            hashes = self._hashes_upto(r, full)
            for i in range(r.num_registered, full):
                self.cache.allocator.register(r.block_table[i], hashes[i])
            r.num_registered = full

    def abort(self, r: Request):
        """Client went away or a stop string matched: drop the request, free its memory."""
        if r.status == Status.WAITING:
            self.waiting.remove(r)
            r.status = Status.FINISHED
            r.finish_reason = "abort"
            r.finish_t = time.perf_counter()
            self.on_admit_failed(r)                 # release any prefix blocks it was holding
        elif r.status == Status.RUNNING:
            self.finish(r, "abort")

    def finish(self, r: Request, reason: str):
        r.status = Status.FINISHED
        r.finish_reason = reason
        r.finish_t = time.perf_counter()
        self._free_memory(r)
        self.running.remove(r)
