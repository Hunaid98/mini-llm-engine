"""Phase 2: greedy, temperature, top-k and top-p sampling, written by hand.

Input:  logits for the LAST position only, shape (B, vocab) - one row per sequence.
Output: next token id per row, shape (B,).

The pipeline (same order as HF transformers / vLLM):
    logits -> float32 -> / temperature -> top-k filter -> top-p filter -> softmax -> random draw
Filtering = setting a logit to -inf, so its probability after softmax is exactly 0.

All math is float32: logits come out of the model in bf16 (about 3 significant
digits), and top-p sums up to 128K probabilities - in bf16 that sum is badly off.
Explanation: notes/02-sampling.md
"""
from dataclasses import dataclass
from typing import Optional

import mlx.core as mx


@dataclass
class SamplingParams:
    temperature: float = 1.0   # 0 -> greedy. <1 sharper, >1 flatter
    top_k: int = 0             # keep only the k most likely tokens. 0 = off
    top_p: float = 1.0         # keep the smallest set whose probability sums to >= p. 1.0 = off
    max_tokens: int = 256      # stop after this many generated tokens
    seed: Optional[int] = None # fixed seed -> same output every run

    def __post_init__(self):
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")


# ---------------------------------------------------------------------------
# Step 1: greedy
# ---------------------------------------------------------------------------
def greedy(logits: mx.array) -> mx.array:
    """Always pick the highest-scoring token. Deterministic, but tends to
    repeat itself in long outputs."""
    return mx.argmax(logits, axis=-1)


# ---------------------------------------------------------------------------
# Step 2: temperature
# ---------------------------------------------------------------------------
def apply_temperature(logits: mx.array, temperature: float) -> mx.array:
    """Divide logits by T before softmax.
    T < 1: gaps between scores grow -> the top token dominates (more focused)
    T > 1: gaps shrink -> the distribution flattens (more random/creative)
    T -> 0 approaches greedy (handled separately to avoid dividing by 0)."""
    return logits / temperature


# ---------------------------------------------------------------------------
# Step 3: top-k
# ---------------------------------------------------------------------------
def apply_top_k(logits: mx.array, k: int) -> mx.array:
    """Keep the k highest logits per row, set the rest to -inf.

    Find the k-th largest value per row and use it as a threshold.
    (Ties at the threshold are all kept - same as HF transformers.)"""
    vocab = logits.shape[-1]
    if k <= 0 or k >= vocab:
        return logits
    # mx.partition puts the k-th largest at index vocab-k without a full sort
    kth = mx.partition(logits, vocab - k, axis=-1)[..., vocab - k : vocab - k + 1]  # (B, 1)
    return mx.where(logits < kth, -mx.inf, logits)


# ---------------------------------------------------------------------------
# Step 4: top-p (nucleus)
# ---------------------------------------------------------------------------
def apply_top_p(logits: mx.array, p: float) -> mx.array:
    """Keep the smallest set of most-likely tokens whose probabilities sum to >= p.

    Unlike top-k, the set size adapts: if the model is confident, 1-2 tokens
    may cover 90%; if unsure, hundreds might be needed.

    probs (sorted desc): 0.40 0.30 0.20 0.10    p = 0.5
    cumsum:              0.40 0.70 0.90 1.00
    mass BEFORE token:   0.00 0.40 0.70 0.90    keep while this < p
    keep:                 yes  yes   no   no    -> 0.40 alone < 0.5, so 0.30 is needed too
    """
    if p >= 1.0:
        return logits
    probs = mx.softmax(logits, axis=-1)
    order = mx.argsort(-probs, axis=-1)                         # indices, most likely first
    sorted_probs = mx.take_along_axis(probs, order, axis=-1)
    mass_before = mx.cumsum(sorted_probs, axis=-1) - sorted_probs
    keep_sorted = mass_before < p                               # the top token is always kept

    # Scatter the decision back from sorted order to vocabulary order.
    # inverse[order[i]] = i  ->  keep[j] = keep_sorted[inverse[j]]
    inverse = mx.argsort(order, axis=-1)
    keep = mx.take_along_axis(keep_sorted, inverse, axis=-1)
    return mx.where(keep, logits, -mx.inf)


# ---------------------------------------------------------------------------
# Step 5: put it together
# ---------------------------------------------------------------------------
def sample(logits: mx.array, params: SamplingParams, key: Optional[mx.array] = None) -> mx.array:
    """(B, vocab) logits -> (B,) token ids."""
    logits = logits.astype(mx.float32)
    if params.temperature == 0:
        return greedy(logits)

    logits = apply_temperature(logits, params.temperature)
    logits = apply_top_k(logits, params.top_k)
    logits = apply_top_p(logits, params.top_p)
    # categorical takes logits (it does the softmax itself) and draws one
    # index per row with probability softmax(logits); -inf rows are never picked
    return mx.random.categorical(logits, axis=-1, key=key)
