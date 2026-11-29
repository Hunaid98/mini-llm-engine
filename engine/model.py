"""Phase 1: the Llama architecture in MLX (RMSNorm, RoPE, GQA attention, SwiGLU MLP).
Done when its logits match bench/reference/logits.npy.

Everything is written with plain mlx.core ops so each step is visible.
nn.Module is only used as a container for weights (so load_weights() works).
Explanation of every piece: notes/01-model.md
"""
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from engine.kv_cache import KVCache, PagedKVCache, PagedMetadata, build_paged_metadata
from engine.paged_attention import paged_attention_decode


# ---------------------------------------------------------------------------
# Step 1: the config
# ---------------------------------------------------------------------------
@dataclass
class ModelArgs:
    hidden_size: int            # d_model: width of every token vector (2048)
    num_hidden_layers: int      # number of transformer blocks (16)
    num_attention_heads: int    # query heads (32)
    num_key_value_heads: int    # key/value heads (8) -> GQA, 4 query heads share 1 KV head
    head_dim: int               # size of one head (64)
    intermediate_size: int      # MLP hidden width (8192)
    vocab_size: int             # 128256
    rms_norm_eps: float         # 1e-5
    rope_theta: float           # 500000
    rope_scaling: Optional[dict]
    tie_word_embeddings: bool   # True: output layer reuses the embedding matrix

    @classmethod
    def from_config(cls, model_path: str | Path) -> "ModelArgs":
        cfg = json.loads((Path(model_path) / "config.json").read_text())
        return cls(
            hidden_size=cfg["hidden_size"],
            num_hidden_layers=cfg["num_hidden_layers"],
            num_attention_heads=cfg["num_attention_heads"],
            num_key_value_heads=cfg["num_key_value_heads"],
            head_dim=cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"]),
            intermediate_size=cfg["intermediate_size"],
            vocab_size=cfg["vocab_size"],
            rms_norm_eps=cfg["rms_norm_eps"],
            rope_theta=cfg["rope_theta"],
            rope_scaling=cfg.get("rope_scaling"),
            tie_word_embeddings=cfg.get("tie_word_embeddings", False),
        )


# ---------------------------------------------------------------------------
# Step 2: RMSNorm
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """y = x / sqrt(mean(x^2) + eps) * weight

    Rescales each token vector to unit "root mean square" size, then lets a
    learned per-channel weight scale it back. No mean subtraction, no bias
    (that's the difference from LayerNorm) -> cheaper, works just as well.
    """

    def __init__(self, dims: int, eps: float, fast: bool = False):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps
        self.fast = fast

    def __call__(self, x: mx.array) -> mx.array:
        if self.fast:
            # Same math in ONE fused GPU kernel (Phase 4: hand-written = ~6 kernels)
            return mx.fast.rms_norm(x, self.weight, self.eps)
        # Square/mean in float32: bf16 has only ~3 significant digits and the
        # sum of 2048 squares would lose precision.
        xf = x.astype(mx.float32)
        rms_inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
        return (xf * rms_inv).astype(x.dtype) * self.weight


# ---------------------------------------------------------------------------
# Step 3: RoPE (rotary position embedding) with Llama 3 frequency scaling
# ---------------------------------------------------------------------------
def llama3_rope_inv_freqs(args: ModelArgs) -> mx.array:
    """One rotation speed (radians per position) for each pair of dimensions.

    Base RoPE:  inv_freq[i] = 1 / theta^(2i / head_dim),  i = 0..31
    Pair 0 spins fast (1 rad/token), pair 31 spins very slowly.

    Llama 3 scaling (lets an 8K-trained model work up to 128K):
      - fast pairs  (wavelength < 8192/4 = 2048 tokens): unchanged
      - slow pairs  (wavelength > 8192/1 = 8192 tokens): slowed down by factor (32)
      - in between: smooth blend of the two
    """
    d = args.head_dim
    inv_freq = 1.0 / (args.rope_theta ** (mx.arange(0, d, 2, dtype=mx.float32) / d))

    sc = args.rope_scaling
    if not sc or sc.get("rope_type") != "llama3":
        return inv_freq

    factor = sc["factor"]
    low_ff = sc.get("low_freq_factor", 1.0)
    high_ff = sc.get("high_freq_factor", 4.0)
    old_ctx = sc.get("original_max_position_embeddings", 8192)

    wavelen = 2 * math.pi / inv_freq                 # tokens per full turn
    low_freq_wavelen = old_ctx / low_ff              # 8192
    high_freq_wavelen = old_ctx / high_ff            # 2048

    # slow pairs: divide speed by factor
    scaled = mx.where(wavelen > low_freq_wavelen, inv_freq / factor, inv_freq)
    # medium pairs: interpolate between "divided by factor" and "unchanged"
    smooth = (old_ctx / wavelen - low_ff) / (high_ff - low_ff)       # 0 -> 1
    smoothed = (1 - smooth) * inv_freq / factor + smooth * inv_freq
    is_medium = (wavelen >= high_freq_wavelen) & (wavelen <= low_freq_wavelen)
    return mx.where(is_medium, smoothed, scaled)


def apply_rope(x: mx.array, inv_freq: mx.array, offset: int = 0, fast: bool = False) -> mx.array:
    """Rotate q or k by an angle that depends on the token's position.

    x: (B, n_heads, L, head_dim). Position of token j is offset + j
    (offset > 0 later, when the KV cache already holds earlier tokens).

    "Non-traditional" layout (what HF Llama weights expect): dimension i is
    paired with dimension i + head_dim/2, not with i + 1.
        x1' = x1*cos - x2*sin
        x2' = x2*cos + x1*sin
    """
    if fast:
        # Fused kernel. It takes periods (1/inv_freq), like mlx-lm's Llama3RoPE.
        return mx.fast.rope(x, x.shape[-1], traditional=False, base=None, scale=1.0,
                            offset=offset, freqs=1.0 / inv_freq)
    L = x.shape[-2]
    pos = mx.arange(offset, offset + L, dtype=mx.float32)        # (L,)
    angles = pos[:, None] * inv_freq[None, :]                     # (L, head_dim/2)
    cos, sin = mx.cos(angles), mx.sin(angles)

    half = x.shape[-1] // 2
    x1 = x[..., :half].astype(mx.float32)
    x2 = x[..., half:].astype(mx.float32)
    out = mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
    return out.astype(x.dtype)


def apply_rope_positions(x: mx.array, inv_freq: mx.array, positions: mx.array) -> mx.array:
    """Phase 6: RoPE where every token has its OWN position.

    x: (T, n_heads, head_dim) - a flattened batch, tokens from many sequences.
    positions: (T,). Same rotation as apply_rope; mx.fast.rope only accepts one
    offset per call, so a batch of sequences at different positions uses this.
    """
    angles = positions.astype(mx.float32)[:, None] * inv_freq[None, :]   # (T, head_dim/2)
    cos = mx.cos(angles)[:, None, :]                                     # (T, 1, head_dim/2)
    sin = mx.sin(angles)[:, None, :]
    half = x.shape[-1] // 2
    x1 = x[..., :half].astype(mx.float32)
    x2 = x[..., half:].astype(mx.float32)
    return mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1).astype(x.dtype)


# ---------------------------------------------------------------------------
# Step 4: Attention with GQA (grouped-query attention)
# ---------------------------------------------------------------------------
class Attention(nn.Module):
    """Each token looks at all earlier tokens and pulls in information from them.

    32 query heads but only 8 key/value heads: each K/V head is shared by a
    group of 4 query heads. Same quality as 32 KV heads in practice, but the
    K/V tensors (and later the KV cache) are 4x smaller.
    """

    def __init__(self, args: ModelArgs, fast: bool = False):
        super().__init__()
        self.fast = fast                                 # fused kernels (Phase 4) vs hand-written
        self.n_heads = args.num_attention_heads          # 32
        self.n_kv_heads = args.num_key_value_heads       # 8
        self.head_dim = args.head_dim                    # 64
        self.scale = args.head_dim ** -0.5               # 1/sqrt(64) = 0.125
        d = args.hidden_size
        # Names match the safetensors keys: self_attn.q_proj.weight, ...
        self.q_proj = nn.Linear(d, self.n_heads * self.head_dim, bias=False)     # 2048 -> 2048
        self.k_proj = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)  # 2048 -> 512
        self.v_proj = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)  # 2048 -> 512
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, d, bias=False)     # 2048 -> 2048

    def __call__(self, x: mx.array, inv_freq: mx.array, mask: Optional[mx.array],
                 cache: Optional["KVCache"] = None) -> mx.array:
        B, L, _ = x.shape          # L = new tokens this call (whole prompt, or 1 when decoding)

        # 1. project, then split the last dim into heads and move heads forward
        #    (B, L, 2048) -> (B, L, 32, 64) -> (B, 32, L, 64)
        q = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        # 2. position information goes into q and k only (v carries content).
        #    With a cache, the new tokens start at position cache.offset, not 0.
        offset = cache.offset if cache is not None else 0
        q = apply_rope(q, inv_freq, offset, self.fast)
        k = apply_rope(k, inv_freq, offset, self.fast)

        # 3. KV cache: store the new k, v and get back ALL keys/values so far.
        #    k, v: (B, 8, L, 64) -> (B, 8, S, 64), S = offset + L = total length
        if cache is not None:
            k, v = cache.update(k, v)

        # 4-6. the attention itself, then merge heads: (B, 32, L, 64) -> (B, L, 2048)
        out = self._attend(q, k, v, mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, self.n_heads * self.head_dim)
        return self.o_proj(out)

    def forward_batch(self, x: mx.array, inv_freq: mx.array, lens: list[int],
                      caches: list[KVCache]) -> mx.array:
        """x: (1, T, 2048) = new tokens of several sequences back to back, lens[i] each.

        Projections run ONCE over all T tokens (that's the batching win).
        Then each sequence is sliced out for RoPE (own offset), cache, and attention.
        """
        q_all = self.q_proj(x)                                  # (1, T, 2048)  one matmul
        k_all = self.k_proj(x)                                    # (1, T, 512)
        v_all = self.v_proj(x)                                    # (1, T, 512)

        outs, start = [], 0
        for L, cache in zip(lens, caches):
            sl = slice(start, start + L)
            q = q_all[:, sl].reshape(1, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = k_all[:, sl].reshape(1, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = v_all[:, sl].reshape(1, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            offset = cache.offset                                 # this sequence's own position
            q = apply_rope(q, inv_freq, offset, self.fast)
            k = apply_rope(k, inv_freq, offset, self.fast)
            k, v = cache.update(k, v)
            mask = causal_mask(L, offset) if L > 1 else None
            out = self._attend(q, k, v, mask)                     # (1, 32, L, 64)
            outs.append(out.transpose(0, 2, 1, 3).reshape(1, L, self.n_heads * self.head_dim))
            start += L

        return self.o_proj(mx.concatenate(outs, axis=1))          # (1, T, 2048)  one matmul

    def forward_paged(self, x: mx.array, inv_freq: mx.array, meta: "PagedMetadata",
                      k_pool: mx.array, v_pool: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Phase 6. x: (1, T, 2048) flattened batch. Returns (out, new k_pool, new v_pool).

        1. projections for all T tokens at once
        2. RoPE with each token's own position
        3. write every new K/V into its pool slot  (one scatter for the whole batch)
        4. attention:
             decode tokens -> gather their block tables into a padded batch,
                              ONE attention call for all of them
             prompt chunks -> one call per chunk (causal mask)
        """
        T = x.shape[1]
        q = self.q_proj(x).reshape(T, self.n_heads, self.head_dim)
        k = self.k_proj(x).reshape(T, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(T, self.n_kv_heads, self.head_dim)
        q = apply_rope_positions(q, inv_freq, meta.positions)
        k = apply_rope_positions(k, inv_freq, meta.positions)

        k_pool[meta.slot_mapping] = k                     # (T, 8, 64) into their slots
        v_pool[meta.slot_mapping] = v

        # The pool seen as blocks: (num_blocks, 16, 8, 64). Indexing it with block ids
        # copies whole 16-token chunks - the closest MLX gets to vLLM's PagedAttention
        # kernel, which reads the blocks in place without any copy.
        bs = meta.block_size
        kb = k_pool.reshape(-1, bs, self.n_kv_heads, self.head_dim)
        vb = v_pool.reshape(-1, bs, self.n_kv_heads, self.head_dim)

        outs = []
        if meta.dec_rows.size and self.fast and self.head_dim % 32 == 0:
            # Our Metal PagedAttention kernel: reads K/V in place through the block
            # tables - no copy (engine/paged_attention.py).
            od = paged_attention_decode(q[meta.dec_rows], k_pool, v_pool, meta.dec_blocks,
                                        meta.dec_lens, self.scale, bs)                # (Bd, 32, 64)
            outs.append(od)
        elif meta.dec_rows.size:
            # Reference path: gather the blocks into a padded batch, then normal attention.
            Bd, nb = meta.dec_blocks.shape
            qd = q[meta.dec_rows][:, :, None, :]                                       # (Bd, 32, 1, 64)
            kd = kb[meta.dec_blocks].reshape(Bd, nb * bs, self.n_kv_heads, self.head_dim)
            vd = vb[meta.dec_blocks].reshape(Bd, nb * bs, self.n_kv_heads, self.head_dim)
            od = self._attend(qd, kd.transpose(0, 2, 1, 3), vd.transpose(0, 2, 1, 3),
                              meta.dec_mask)                                           # (Bd, 32, 1, 64)
            outs.append(od[:, :, 0, :])                                                # (Bd, 32, 64)
        for row, L, blocks, S, mask in meta.prefills:
            qp = q[row: row + L].transpose(1, 0, 2)[None]                              # (1, 32, L, 64)
            kp = kb[blocks].reshape(-1, self.n_kv_heads, self.head_dim)[:S]            # (S, 8, 64)
            vp = vb[blocks].reshape(-1, self.n_kv_heads, self.head_dim)[:S]
            outs.append(self._attend(qp, kp.transpose(1, 0, 2)[None], vp.transpose(1, 0, 2)[None],
                                     mask)[0].transpose(1, 0, 2))                      # (L, 32, 64)

        out = mx.concatenate(outs, axis=0)[meta.out_order]               # back to token order
        return self.o_proj(out.reshape(1, T, -1)), k_pool, v_pool

    def _attend(self, q: mx.array, k: mx.array, v: mx.array, mask: Optional[mx.array]) -> mx.array:
        """softmax(q kᵀ / √d + mask) v.   q: (B, 32, L, 64), k/v: (B, 8, S, 64) -> (B, 32, L, 64)"""
        if self.fast:
            # Fused kernel (FlashAttention-style): handles GQA itself and never
            # stores the L x S score matrix (Phase 4: -1.1 GB at 2048 tokens).
            return mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask=None if mask is None else mask.astype(q.dtype))

        B, _, L, _ = q.shape
        # 4. GQA without copying: group the 32 query heads as 8 groups x 4.
        #    Each group of 4 reads the same KV head via broadcasting (the size-1 axis).
        #    q: (B, 8, 4, L, 64)   k, v: (B, 8, 1, S, 64)
        #    (mx.repeat would copy the whole cache 4x on every decode step.)
        g = self.n_heads // self.n_kv_heads
        q = q.reshape(B, self.n_kv_heads, g, L, self.head_dim)
        k = k[:, :, None]
        v = v[:, :, None]

        # 5. scores[i, j] = how much new token i attends to token j (old or new)
        #    (B, 8, 4, L, 64) @ (B, 8, 1, 64, S) -> (B, 8, 4, L, S)
        scores = (q.astype(mx.float32) @ k.astype(mx.float32).swapaxes(-1, -2)) * self.scale
        if mask is not None:
            if mask.ndim == 4:                             # per-sequence mask (B, 1, L, S), Phase 6
                mask = mask[:, :, None]                    # -> (B, 1, 1, L, S) to match the 8x4 groups
            scores = scores + mask                         # -inf on future tokens, shape (L, S)
        weights = mx.softmax(scores, axis=-1)               # each row sums to 1

        # 6. weighted sum of values
        #    (B, 8, 4, L, S) @ (B, 8, 1, S, 64) -> (B, 8, 4, L, 64) -> (B, 32, L, 64)
        out = (weights @ v.astype(mx.float32)).astype(q.dtype)
        return out.reshape(B, self.n_heads, L, self.head_dim)


def causal_mask(L: int, offset: int = 0, dtype=mx.float32) -> mx.array:
    """(L, offset + L) matrix for L new tokens after `offset` cached ones.

    New token i sits at position offset + i and may see every key j <= offset + i:
    all cached tokens, plus new tokens up to itself.

        offset=2, L=2        j=0  j=1  j=2  j=3
        i=0 (position 2)  [   0    0    0   -inf ]
        i=1 (position 3)  [   0    0    0    0   ]
    """
    i = mx.arange(offset, offset + L)[:, None]
    j = mx.arange(offset + L)[None, :]
    return mx.where(j > i, -mx.inf, 0.0).astype(dtype)


# ---------------------------------------------------------------------------
# Step 5: MLP (SwiGLU)
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    """Per-token "thinking" step: out = down( silu(gate(x)) * up(x) )

    gate decides how much of each of the 8192 features to let through,
    up provides the feature values, down projects back to 2048.
    """

    def __init__(self, args: ModelArgs):
        super().__init__()
        d, h = args.hidden_size, args.intermediate_size
        self.gate_proj = nn.Linear(d, h, bias=False)   # 2048 -> 8192
        self.up_proj = nn.Linear(d, h, bias=False)     # 2048 -> 8192
        self.down_proj = nn.Linear(h, d, bias=False)   # 8192 -> 2048

    def __call__(self, x: mx.array) -> mx.array:
        g = self.gate_proj(x)
        silu = g * mx.sigmoid(g)                       # SiLU / "swish"
        return self.down_proj(silu * self.up_proj(x))


# ---------------------------------------------------------------------------
# Step 6: one transformer block
# ---------------------------------------------------------------------------
class TransformerBlock(nn.Module):
    """Pre-norm residual block:
        h   = x + attention(norm(x))
        out = h + mlp(norm(h))
    The residual stream x flows straight through; each sub-layer only adds to it.
    """

    def __init__(self, args: ModelArgs, fast: bool = False):
        super().__init__()
        self.input_layernorm = RMSNorm(args.hidden_size, args.rms_norm_eps, fast)
        self.self_attn = Attention(args, fast)
        self.post_attention_layernorm = RMSNorm(args.hidden_size, args.rms_norm_eps, fast)
        self.mlp = MLP(args)

    def __call__(self, x: mx.array, inv_freq: mx.array, mask: Optional[mx.array],
                 cache: Optional[KVCache] = None) -> mx.array:
        h = x + self.self_attn(self.input_layernorm(x), inv_freq, mask, cache)
        return h + self.mlp(self.post_attention_layernorm(h))

    def forward_batch(self, x: mx.array, inv_freq: mx.array, lens: list[int],
                      caches: list[KVCache]) -> mx.array:
        """Same block, flattened batch (see Llama.forward_batch). Norms and MLP are
        per-token, so they don't care which sequence a token belongs to."""
        h = x + self.self_attn.forward_batch(self.input_layernorm(x), inv_freq, lens, caches)
        return h + self.mlp(self.post_attention_layernorm(h))

    def forward_paged(self, x, inv_freq, meta, k_pool, v_pool):
        a, k_pool, v_pool = self.self_attn.forward_paged(self.input_layernorm(x), inv_freq, meta, k_pool, v_pool)
        h = x + a
        return h + self.mlp(self.post_attention_layernorm(h)), k_pool, v_pool


# ---------------------------------------------------------------------------
# Step 7: the full model
# ---------------------------------------------------------------------------
class LlamaModel(nn.Module):
    """Everything under the "model." prefix in the safetensors file."""

    def __init__(self, args: ModelArgs, fast: bool = False):
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [TransformerBlock(args, fast) for _ in range(args.num_hidden_layers)]
        self.norm = RMSNorm(args.hidden_size, args.rms_norm_eps, fast)


class Llama(nn.Module):
    """token ids (B, L) -> logits (B, L, vocab_size)

    fast=False: hand-written ops (the readable reference, Phase 1)
    fast=True:  fused MLX kernels for RMSNorm, RoPE, attention (Phase 4) - same math
    """

    def __init__(self, args: ModelArgs, fast: bool = False):
        super().__init__()
        self.args = args
        self.fast = fast
        self.model = LlamaModel(args, fast)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        # Fixed (not learned) -> computed once. Leading underscore keeps it out
        # of parameters(), so load_weights() doesn't expect it in the file.
        self._inv_freq = llama3_rope_inv_freqs(args)

    def __call__(self, tokens: mx.array, cache: Optional[list[KVCache]] = None,
                 last_only: bool = False) -> mx.array:
        """tokens: (B, L) NEW tokens only.
        cache:  one KVCache per layer (holding earlier tokens), or None = no cache.
        last_only: return logits for the last position only -> (B, 1, vocab).
                   Generation never needs the other rows, and for a long prompt
                   they are an L x 128256 matmul that would be thrown away."""
        B, L = tokens.shape
        offset = cache[0].offset if cache is not None else 0         # tokens already cached
        h = self.model.embed_tokens(tokens)                          # (B, L, 2048)
        # Decoding 1 token: it may see everything -> no mask needed.
        mask = causal_mask(L, offset) if L > 1 else None
        for i, layer in enumerate(self.model.layers):                # 16x
            h = layer(h, self._inv_freq, mask, cache[i] if cache is not None else None)
        if last_only:
            h = h[:, -1:, :]
        h = self.model.norm(h)
        return self._logits(h)

    def _logits(self, h: mx.array) -> mx.array:
        if self.args.tie_word_embeddings:
            # Reuse the embedding matrix: score = dot(h, embedding of each token).
            # as_linear = h @ weight.T, and also works when the embedding is 4-bit (Phase 9).
            return self.model.embed_tokens.as_linear(h)              # (..., vocab)
        return self.lm_head(h)

    # -----------------------------------------------------------------------
    # Phase 5: many sequences in one forward pass (continuous batching)
    # -----------------------------------------------------------------------
    def forward_batch(self, chunks: list[list[int]], caches: list[list[KVCache]]) -> mx.array:
        """Run several sequences together. Returns next-token logits per sequence: (N, vocab).

        chunks[i]: the NEW tokens of sequence i this step - its whole prompt (or a
                   piece of it) when prefilling, or exactly 1 token when decoding.
        caches[i]: sequence i's own per-layer KV caches (different lengths are fine).

        All new tokens are concatenated into ONE row ("flattened batch"):
            seq A decoding: [a]        seq B decoding: [b]      seq C prefilling: [c1 c2 c3]
            -> tokens = [a, b, c1, c2, c3]   shape (1, 5)
        Embedding, norms, q/k/v/o projections and the MLP - where ~all weights are -
        process every token in one matmul, so the weights are read from memory ONCE
        for the whole batch. Only attention is done per sequence (own cache, own length).
        """
        lens = [len(c) for c in chunks]
        tokens = mx.array([t for c in chunks for t in c])[None]     # (1, T), T = sum(lens)
        h = self.model.embed_tokens(tokens)                          # (1, T, 2048)
        for li, layer in enumerate(self.model.layers):
            h = layer.forward_batch(h, self._inv_freq, lens, [c[li] for c in caches])
        # Only each sequence's LAST new token predicts its next token.
        last_idx = mx.array([sum(lens[: i + 1]) - 1 for i in range(len(lens))])
        h = self.model.norm(h[0, last_idx])                          # (N, 2048)
        return self._logits(h)                                       # (N, vocab)

    # -----------------------------------------------------------------------
    # Phase 6: the same flattened batch, with a paged KV cache
    # -----------------------------------------------------------------------
    def forward_paged(self, chunks: list[list[int]], cached: list[int],
                      block_tables: list[list[int]], cache: "PagedKVCache") -> mx.array:
        """chunks[i]: new tokens of sequence i; cached[i]: tokens already in its blocks;
        block_tables[i]: its block ids (must already cover cached[i] + len(chunks[i])).
        Returns next-token logits per sequence: (N, vocab)."""
        meta = build_paged_metadata([len(c) for c in chunks], cached, block_tables, cache.block_size)
        tokens = mx.array([t for c in chunks for t in c])[None]     # (1, T)
        h = self.model.embed_tokens(tokens)
        for li, layer in enumerate(self.model.layers):
            h, cache.k[li], cache.v[li] = layer.forward_paged(h, self._inv_freq, meta,
                                                              cache.k[li], cache.v[li])
        h = self.model.norm(h[0, meta.last_rows])                    # (N, 2048)
        return self._logits(h)
