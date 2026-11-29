"""Phase 4: measures TTFT, tokens/sec and memory. Rerun after every phase.

    uv run python bench/benchmark.py --label phase3                 # ours + mlx-lm, save results
    uv run python bench/benchmark.py --label phase5 --compare phase3
    uv run python bench/benchmark.py --engine ours --lengths 128 512 --decode 64   # quick run

Fairness rules:
  - each engine runs in its OWN process (two models in one process can exhaust 16 GB)
  - identical prompt token ids for both (fixed seed), no chat template
  - stop tokens disabled -> every run generates exactly --decode tokens
  - one warm-up run first (Metal compiles kernels on first use)
  - same clock for both: wall time from "start" to each token arriving in Python

Metrics:
  TTFT          time to first token = prefill of the whole prompt + first sample
  prefill tok/s prompt_len / TTFT
  decode tok/s  (tokens - 1) / (time after the first token)
  peak memory   mx.get_peak_memory() during the run (weights + KV cache + temporaries)
  % ceiling     decode speed vs the memory-bandwidth limit (see notes/04-benchmark.md)
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL = "models/Llama-3.2-1B-Instruct"
RESULTS = ROOT / "bench" / "results"
BANDWIDTH_GBS = 120.0          # Apple M4 unified memory bandwidth (spec sheet)


def make_prompt(n: int, seed: int = 0) -> list[int]:
    """Deterministic 'random' token ids. Speed doesn't depend on content, and
    random ids give both engines exactly the same input of exactly n tokens."""
    import numpy as np
    return np.random.default_rng(seed).integers(1000, 100_000, size=n).tolist()


# ---------------------------------------------------------------------------
# One engine, one process
# ---------------------------------------------------------------------------
def timed_stream(token_iter):
    """Consume a token generator; return (ttft_s, total_s, n_tokens)."""
    start = time.perf_counter()
    first = None
    n = 0
    for _ in token_iter:
        n += 1
        if first is None:
            first = time.perf_counter() - start
    return first, time.perf_counter() - start, n


def run_ours(lengths, decode):
    import mlx.core as mx
    from engine.engine import Engine
    from engine.sampler import SamplingParams

    e = Engine(MODEL)
    e.stop_ids = set()                                   # always generate exactly `decode` tokens
    params = SamplingParams(temperature=0, max_tokens=decode)
    weights_gb = sum(v.nbytes for _, v in __import__("mlx.utils", fromlist=["x"]).tree_flatten(e.model.parameters())) / 1e9

    timed_stream(e.generate_tokens(make_prompt(32), SamplingParams(temperature=0, max_tokens=8)))  # warm-up
    rows = []
    for n in lengths:
        mx.clear_cache()
        mx.reset_peak_memory()
        ttft, total, toks = timed_stream(e.generate_tokens(make_prompt(n), params))
        rows.append(dict(prompt=n, tokens=toks, ttft_s=ttft, total_s=total,
                         peak_gb=mx.get_peak_memory() / 1e9))
    return dict(engine="ours", weights_gb=weights_gb, rows=rows)


def run_mlx_lm(lengths, decode):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm import load, stream_generate

    model, tok = load(MODEL)
    try:
        tok._eos_token_ids = set()                       # disable stop tokens (internal attribute)
    except Exception:
        pass
    weights_gb = sum(v.nbytes for _, v in tree_flatten(model.parameters())) / 1e9

    timed_stream(stream_generate(model, tok, make_prompt(32), max_tokens=8))   # warm-up
    rows = []
    for n in lengths:
        mx.clear_cache()
        mx.reset_peak_memory()
        ttft, total, toks = timed_stream(stream_generate(model, tok, make_prompt(n), max_tokens=decode))
        rows.append(dict(prompt=n, tokens=toks, ttft_s=ttft, total_s=total,
                         peak_gb=mx.get_peak_memory() / 1e9))
    return dict(engine="mlx-lm", weights_gb=weights_gb, rows=rows)


# ---------------------------------------------------------------------------
# Derived metrics + printing
# ---------------------------------------------------------------------------
KV_BYTES_PER_TOKEN = 16 * 2 * 8 * 64 * 2       # layers x (K,V) x kv_heads x head_dim x bf16 = 32 KB


def enrich(result):
    for r in result["rows"]:
        r["prefill_tps"] = r["prompt"] / r["ttft_s"]
        r["decode_tps"] = (r["tokens"] - 1) / (r["total_s"] - r["ttft_s"])
        ctx = r["prompt"] + r["tokens"] / 2                  # average context during decode
        r["kv_mb"] = KV_BYTES_PER_TOKEN * (r["prompt"] + r["tokens"]) / 1e6
        # Each decode step must read all weights + the KV cache once from memory:
        bytes_per_step = result["weights_gb"] * 1e9 + KV_BYTES_PER_TOKEN * ctx
        r["ceiling_tps"] = BANDWIDTH_GBS * 1e9 / bytes_per_step
        r["pct_ceiling"] = 100 * r["decode_tps"] / r["ceiling_tps"]
    return result


def print_table(results):
    print(f"\n{'engine':8} {'prompt':>6} {'TTFT ms':>8} {'prefill t/s':>11} {'decode t/s':>10} "
          f"{'% ceiling':>9} {'peak GB':>8} {'KV MB':>6}")
    print("-" * 74)
    for res in results:
        for r in res["rows"]:
            print(f"{res['engine']:8} {r['prompt']:>6} {r['ttft_s'] * 1000:>8.0f} {r['prefill_tps']:>11.0f} "
                  f"{r['decode_tps']:>10.1f} {r['pct_ceiling']:>8.0f}% {r['peak_gb']:>8.2f} {r['kv_mb']:>6.0f}")
        print()
    if len(results) == 2:
        ours, ref = results
        print("ours as % of mlx-lm:  (higher = better; TTFT: lower = better)")
        for a, b in zip(ours["rows"], ref["rows"]):
            print(f"  prompt {a['prompt']:>5}: decode {100 * a['decode_tps'] / b['decode_tps']:5.0f}%   "
                  f"prefill {100 * a['prefill_tps'] / b['prefill_tps']:5.0f}%   "
                  f"TTFT {a['ttft_s'] / b['ttft_s']:.2f}x   peak mem {a['peak_gb'] - b['peak_gb']:+.2f} GB")


def compare(label_new, label_old):
    new = json.loads((RESULTS / f"{label_new}.json").read_text())
    old = json.loads((RESULTS / f"{label_old}.json").read_text())
    o_old = next(r for r in old if r["engine"] == "ours")
    o_new = next(r for r in new if r["engine"] == "ours")
    print(f"\nours: {label_new} vs {label_old}")
    for a, b in zip(o_new["rows"], o_old["rows"]):
        print(f"  prompt {a['prompt']:>5}: decode {b['decode_tps']:5.1f} -> {a['decode_tps']:5.1f} t/s "
              f"({100 * (a['decode_tps'] / b['decode_tps'] - 1):+.0f}%)   "
              f"TTFT {b['ttft_s'] * 1000:.0f} -> {a['ttft_s'] * 1000:.0f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["ours", "mlx-lm", "both"], default="both")
    ap.add_argument("--lengths", type=int, nargs="+", default=[128, 512, 1024, 2048])
    ap.add_argument("--decode", type=int, default=128)
    ap.add_argument("--label", help="save results to bench/results/<label>.json")
    ap.add_argument("--compare", help="label of an earlier run to compare against")
    ap.add_argument("--_child", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a._child:                                     # inside the subprocess: run one engine, print JSON
        fn = run_ours if a.engine == "ours" else run_mlx_lm
        print("RESULT_JSON " + json.dumps(fn(a.lengths, a.decode)))
        return

    engines = ["ours", "mlx-lm"] if a.engine == "both" else [a.engine]
    results = []
    for eng in engines:
        print(f"==> running {eng} (separate process) ...", flush=True)
        out = subprocess.run(
            [sys.executable, __file__, "--_child", "--engine", eng, "--decode", str(a.decode),
             "--lengths", *map(str, a.lengths)],
            cwd=ROOT, capture_output=True, text=True)
        line = next((l for l in out.stdout.splitlines() if l.startswith("RESULT_JSON ")), None)
        if line is None:
            print(out.stdout[-2000:], out.stderr[-3000:])
            sys.exit(f"{eng} failed")
        results.append(enrich(json.loads(line[len("RESULT_JSON "):])))

    print_table(results)
    if a.label:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / f"{a.label}.json").write_text(json.dumps(results, indent=2))
        print(f"\nsaved bench/results/{a.label}.json")
        if a.compare:
            compare(a.label, a.compare)


if __name__ == "__main__":
    main()
