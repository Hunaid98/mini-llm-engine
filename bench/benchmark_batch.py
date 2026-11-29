"""Phase 5 benchmark: many requests - sequential vs static vs continuous batching.

All requests arrive at t=0 with random prompt lengths and random output lengths
(stop tokens disabled so every run does identical work).
    uv run python bench/benchmark_batch.py
    uv run python bench/benchmark_batch.py --requests 16 --modes seq cont8
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np

from engine.engine import LLMEngine
from engine.sampler import SamplingParams

MODES = {                     # name: (max_num_seqs, static, paged)
    "seq": (1, False, False),
    "static8": (8, True, False),
    "cont8": (8, False, False),       # Phase 5: per-request caches, attention per request
    "cont32": (32, False, False),
    "paged8": (8, False, True),       # Phase 6: block pool, one attention call for all decodes
    "paged32": (32, False, True),
    "paged64": (64, False, True),
}


def make_workload(n, seed=0):
    rng = np.random.default_rng(seed)
    return [(rng.integers(1000, 100_000, int(rng.integers(64, 257))).tolist(),   # prompt 64-256 tok
             int(rng.integers(32, 257)))                                         # output 32-256 tok
            for _ in range(n)]


def run(eng: LLMEngine, workload, max_num_seqs, static, paged, budget):
    pool = eng._pool
    eng.kv_cache = pool if paged else None
    eng.configure(max_num_seqs, budget, static)
    eng.requests.clear()
    mx.clear_cache()
    mx.reset_peak_memory()
    start = time.perf_counter()
    ids = [eng.add_request(p, SamplingParams(temperature=0, max_tokens=n)) for p, n in workload]
    for rid in ids:
        eng.requests[rid].arrival_t = start
    steps = max_blocks = 0
    while eng.has_unfinished():
        eng.step()
        steps += 1
        if paged:
            max_blocks = max(max_blocks, pool.num_blocks - pool.allocator.num_free)
    wall = time.perf_counter() - start
    reqs = [eng.requests[rid] for rid in ids]
    gen = sum(len(r.output_ids) for r in reqs)
    ttft = np.array([r.first_token_t - start for r in reqs])
    lat = np.array([r.finish_t - start for r in reqs])
    return dict(wall=wall, steps=steps, tok_s=gen / wall, gen=gen,
                ttft_mean=ttft.mean(), ttft_p95=np.percentile(ttft, 95),
                lat_mean=lat.mean(), lat_p95=np.percentile(lat, 95),
                peak_gb=mx.get_peak_memory() / 1e9, tokens_per_step=gen / steps,
                kv_used_mb=max_blocks * pool.bytes_per_block(16, 8, 64) / 1e6 if paged else float("nan"),
                preempt=eng.scheduler.num_preemptions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=32)
    ap.add_argument("--budget", type=int, default=512, help="max_num_batched_tokens")
    ap.add_argument("--modes", nargs="+", default=list(MODES))
    ap.add_argument("--kv-gb", type=float, default=2.0, help="paged KV pool size")
    a = ap.parse_args()

    eng = LLMEngine(paged=True, kv_cache_gb=a.kv_gb)
    eng._pool = eng.kv_cache
    eng.stop_ids = set()
    workload = make_workload(a.requests)
    print(f"{a.requests} requests | prompts {min(len(p) for p, _ in workload)}-{max(len(p) for p, _ in workload)} tok | "
          f"outputs {min(n for _, n in workload)}-{max(n for _, n in workload)} tok | "
          f"{sum(n for _, n in workload)} tokens to generate | budget {a.budget} tok/step")
    run(eng, make_workload(4, seed=1), 4, False, False, a.budget)             # warm-up
    run(eng, make_workload(4, seed=1), 4, False, True, a.budget)

    print(f"\n{'mode':8} {'wall s':>7} {'tok/s':>7} {'speedup':>7} {'tok/step':>8} "
          f"{'TTFT avg':>8} {'TTFT p95':>8} {'latency avg':>11} {'peak GB':>7} {'KV used MB':>10} {'preempt':>7}")
    print("-" * 101)
    base = None
    for m in a.modes:
        r = run(eng, workload, *MODES[m], a.budget)
        base = base or r["tok_s"]
        print(f"{m:8} {r['wall']:>7.1f} {r['tok_s']:>7.1f} {r['tok_s'] / base:>6.1f}x {r['tokens_per_step']:>8.1f} "
              f"{r['ttft_mean']:>7.1f}s {r['ttft_p95']:>7.1f}s {r['lat_mean']:>10.1f}s {r['peak_gb']:>7.2f} "
              f"{r['kv_used_mb']:>10.0f} {r['preempt']:>7}", flush=True)


if __name__ == "__main__":
    main()
