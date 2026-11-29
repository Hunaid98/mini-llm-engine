"""Phase 7 benchmark: prefix caching on vs off.

Workload like a real chat app: every request starts with the same long system
prompt, followed by a short unique question.
    uv run python bench/benchmark_prefix.py
    uv run python bench/benchmark_prefix.py --system 2000 --requests 64
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np

from engine.engine import LLMEngine
from engine.kv_cache import PagedKVCache
from engine.sampler import SamplingParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=32)
    ap.add_argument("--system", type=int, default=1000, help="shared system prompt length (tokens)")
    ap.add_argument("--question", type=int, default=50, help="unique part of each prompt")
    ap.add_argument("--output", type=int, default=64)
    a = ap.parse_args()

    rng = np.random.default_rng(0)
    system = rng.integers(1000, 100_000, a.system).tolist()
    prompts = [system + rng.integers(1000, 100_000, a.question).tolist() for _ in range(a.requests)]

    eng = LLMEngine(prefix_caching=True)
    eng.stop_ids = set()
    args = eng.model.args
    print(f"{a.requests} requests | shared system prompt {a.system} tok + {a.question} unique | {a.output} output tok each")
    print(f"\n{'prefix cache':12} {'wall s':>7} {'tok/s':>7} {'TTFT avg':>9} {'TTFT p95':>9} "
          f"{'prompt tok computed':>19} {'reused':>7}")
    print("-" * 78)
    for on in (False, True, False, True):        # run each twice: the first pair also warms up
        eng.kv_cache = PagedKVCache.from_memory(args, 2.0, prefix_caching=on)
        eng.configure(max_num_seqs=32, max_num_batched_tokens=512)
        mx.clear_cache()
        start = time.perf_counter()
        ids = [eng.add_request(p, SamplingParams(temperature=0, max_tokens=a.output)) for p in prompts]
        for i in ids:
            eng.requests[i].arrival_t = start
        while eng.has_unfinished():
            eng.step()
        wall = time.perf_counter() - start
        reqs = [eng.requests.pop(i) for i in ids]
        ttft = np.array([r.first_token_t - start for r in reqs])
        reused = sum(r.num_prefix_hit for r in reqs)
        total_prompt = sum(len(r.prompt_ids) for r in reqs)
        print(f"{'ON' if on else 'off':12} {wall:>7.1f} {a.requests * a.output / wall:>7.1f} {ttft.mean():>8.2f}s "
              f"{np.percentile(ttft, 95):>8.2f}s {total_prompt - reused:>19,} {100 * reused / total_prompt:>6.0f}%", flush=True)
        del eng.kv_cache


if __name__ == "__main__":
    main()
