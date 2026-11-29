"""Phase 4 experiment: where do we lose time vs mlx-lm?

Adds one optimisation at a time (patched in at runtime, engine code untouched)
and measures prefill + decode at two context lengths. Every variant is first
checked against bench/reference/logits.npy so a fast-but-wrong variant can't count.

  v0  baseline        our hand-written ops, float32 attention, sync every step
  v1  + fused SDPA    mx.fast.scaled_dot_product_attention (bf16, no L x S matrix in memory)
  v2  + fused norm/rope  mx.fast.rms_norm, mx.fast.rope
  v3  + async decode  queue step n+1 on the GPU before reading token n on the CPU

    uv run python bench/gap_analysis.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np

import engine.model as M
from engine.kv_cache import make_cache
from engine.loader import load_model

# ---------------------------------------------------------------------------
# Fused replacements (same math as engine/model.py, one GPU kernel each)
# ---------------------------------------------------------------------------
_orig = dict(attn=M.Attention.__call__, norm=M.RMSNorm.__call__, rope=M.apply_rope)


def fast_rope(x, inv_freq, offset=0):
    # mx.fast.rope wants periods (1/inv_freq), same convention as mlx-lm's Llama3RoPE
    return mx.fast.rope(x, x.shape[-1], traditional=False, base=None, scale=1.0,
                        offset=offset, freqs=1.0 / inv_freq)


def fast_norm(self, x):
    return mx.fast.rms_norm(x, self.weight, self.eps)


def fast_attn(self, x, inv_freq, mask, cache=None):
    B, L, _ = x.shape
    q = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
    k = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
    v = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
    offset = cache.offset if cache is not None else 0
    q = M.apply_rope(q, inv_freq, offset)          # looked up at call time -> respects v2 patch
    k = M.apply_rope(k, inv_freq, offset)
    if cache is not None:
        k, v = cache.update(k, v)
    # Handles GQA itself (32 q heads, 8 kv heads) and never builds the full score matrix
    out = mx.fast.scaled_dot_product_attention(
        q, k, v, scale=self.scale, mask=None if mask is None else mask.astype(q.dtype))
    out = out.transpose(0, 2, 1, 3).reshape(B, L, self.n_heads * self.head_dim)
    return self.o_proj(out)


def set_variant(v):
    M.Attention.__call__ = fast_attn if v >= 1 else _orig["attn"]
    M.RMSNorm.__call__ = fast_norm if v >= 2 else _orig["norm"]
    M.apply_rope = fast_rope if v >= 2 else _orig["rope"]


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------
def check_correct(model):
    tokens = np.load("bench/reference/tokens.npy")
    ref = np.load("bench/reference/logits.npy")[0]
    ours = np.array(model(mx.array(tokens)[None]).astype(mx.float32))[0]
    top2 = np.sort(ref, -1)[:, -2:]
    agree = (ours.argmax(-1) == ref.argmax(-1)) | ((top2[:, 1] - top2[:, 0]) < 0.25)
    return np.abs(ours - ref).max(), agree.all()


def step(model, tok, cache):
    logits = model(tok, cache, last_only=True)
    return mx.argmax(logits[:, -1, :], axis=-1)            # greedy, stays lazy


def measure(model, ctx, n_decode, use_async):
    prompt = mx.array(np.random.default_rng(0).integers(1000, 100_000, ctx))[None]
    cache = make_cache(model.args.num_hidden_layers)
    mx.clear_cache()
    mx.reset_peak_memory()

    t0 = time.perf_counter()
    y = step(model, prompt, cache)
    y.item()
    ttft = time.perf_counter() - t0

    t0 = time.perf_counter()
    if not use_async:
        for _ in range(n_decode):                          # build graph, run it, WAIT, repeat
            y = step(model, y[:, None], cache)
            y.item()
    else:
        nxt = step(model, y[:, None], cache)
        mx.async_eval(nxt)                                  # GPU starts on step 1 ...
        for _ in range(n_decode - 1):
            after = step(model, nxt[:, None], cache)        # ... while Python builds step 2
            mx.async_eval(after)
            nxt.item()                                      # read step 1's token (usually ready)
            nxt = after
        nxt.item()
    decode = n_decode / (time.perf_counter() - t0)
    return ttft, decode, mx.get_peak_memory() / 1e9


def main():
    model, _ = load_model()
    names = ["v0 baseline (ours)", "v1 + fused SDPA", "v2 + fused norm/rope", "v3 + async decode"]
    print(f"{'variant':22} {'max diff':>8} {'ok':>3} | {'ctx':>5} {'TTFT ms':>8} {'decode t/s':>10} {'peak GB':>8}")
    print("-" * 75)
    for v, name in enumerate(names):
        set_variant(v)
        diff, ok = check_correct(model)
        measure(model, 64, 8, v >= 3)                       # warm-up for this variant's kernels
        for ctx in (128, 2048):
            ttft, dec, peak = measure(model, ctx, 128, v >= 3)
            label = name if ctx == 128 else ""
            d = f"{diff:8.3f} {'yes' if ok else 'NO':>3}" if ctx == 128 else " " * 12
            print(f"{label:22} {d} | {ctx:>5} {ttft * 1000:>8.0f} {dec:>10.1f} {peak:>8.2f}")
    print("\nmlx-lm reference (bench/results/phase3.json): ctx 128 -> 36.4 t/s, ctx 2048 -> 36.3 t/s, TTFT 1615 ms, 3.01 GB")


if __name__ == "__main__":
    main()
