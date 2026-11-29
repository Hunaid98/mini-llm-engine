"""Phase 6: a PagedAttention decode kernel, written in Metal.

The gather approach (copy each request's blocks into a padded batch, then run
normal attention) copies the WHOLE KV history every layer, every step. At 32
requests x 1000 tokens that's ~1 GB of copying per step just to read it once.

This kernel reads K/V straight out of the block pool via the block table -
the same idea as vLLM's PagedAttention CUDA kernel - so nothing is copied.

Work split: one SIMD group (32 GPU threads) per (request, query head).
Each thread owns head_dim/32 dimensions (2 for 64, 4 for 128). For each cached token:
    score = q . k            (each thread: its few products, then simd_sum adds the 32 partials)
    online softmax update    (running max m, running sum l, running weighted sum acc)
Online softmax (the FlashAttention trick): instead of storing all scores, keep
    m = max score so far,  l = sum exp(score - m),  acc = sum exp(score - m) * v
and rescale l and acc by exp(m_old - m_new) whenever the max grows.
At the end: out = acc / l. Same result as softmax(scores) @ V, in one pass.

To use more of the GPU, each request/head is split across W SIMD groups that
handle every W-th token; their partial (m, l, acc) are merged at the end.
"""
import mlx.core as mx

_SOURCE = """
    // grid: x = 32 lanes * W groups, y = query head, z = request
    // Each of the 32 lanes owns DPT = D/32 consecutive dims (2 for head_dim 64, 4 for 128).
    uint lane = thread_position_in_threadgroup.x % 32;
    uint w    = thread_position_in_threadgroup.x / 32;     // which SIMD group of this head
    uint h    = threadgroup_position_in_grid.y;
    uint b    = threadgroup_position_in_grid.z;
    uint kvh  = h / (NH / KVH);                             // GQA: several query heads share 1 KV head

    int S = seq_lens[b];
    float sc = scale[0];
    uint qbase = (b * NH + h) * D + lane * DPT;
    float qv[DPT], acc[DPT];
    for (int i = 0; i < DPT; i++) { qv[i] = float(q[qbase + i]) * sc; acc[i] = 0.0f; }

    float m = -INFINITY, l = 0.0f;
    for (int t = w; t < S; t += W) {
        int blk  = block_tables[b * NB + t / BS];           // which block holds token t
        int slot = blk * BS + t % BS;                       // its slot inside the pool
        uint kb  = (slot * KVH + kvh) * D + lane * DPT;
        float part = 0.0f;
        for (int i = 0; i < DPT; i++) part += qv[i] * float(k_pool[kb + i]);
        float s  = simd_sum(part);                          // q . k over all D dims
        float m_new = max(m, s);
        float corr  = exp(m - m_new);                       // rescale old sums to the new max
        float p     = exp(s - m_new);
        l = l * corr + p;
        for (int i = 0; i < DPT; i++) acc[i] = acc[i] * corr + p * float(v_pool[kb + i]);
        m = m_new;
    }

    // merge the W partial results (each SIMD group saw a different subset of tokens)
    threadgroup float tm[W], tl[W], ta[W][D];
    if (lane == 0) { tm[w] = m; tl[w] = l; }
    for (int i = 0; i < DPT; i++) ta[w][lane * DPT + i] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (w == 0) {
        float M = -INFINITY;
        for (int j = 0; j < W; j++) M = max(M, tm[j]);
        float L = 0.0f, A[DPT];
        for (int i = 0; i < DPT; i++) A[i] = 0.0f;
        for (int j = 0; j < W; j++) {
            float c = (tm[j] == -INFINITY) ? 0.0f : exp(tm[j] - M);
            L += tl[j] * c;
            for (int i = 0; i < DPT; i++) A[i] += ta[j][lane * DPT + i] * c;
        }
        for (int i = 0; i < DPT; i++) out[qbase + i] = A[i] / L;
    }
"""

_kernel = mx.fast.metal_kernel(
    name="paged_attention_decode",
    input_names=["q", "k_pool", "v_pool", "block_tables", "seq_lens", "scale"],
    output_names=["out"],
    source=_SOURCE,
)


def paged_attention_decode(q: mx.array, k_pool: mx.array, v_pool: mx.array,
                           block_tables: mx.array, seq_lens: mx.array, scale: float,
                           block_size: int, groups: int = 8) -> mx.array:
    """q: (B, n_heads, head_dim) - one new token per request.
    k_pool, v_pool: (num_slots, n_kv_heads, head_dim).
    block_tables: (B, nb_max) int32; seq_lens: (B,) int32 = tokens to attend to (incl. the new one).
    Returns (B, n_heads, head_dim) in q's dtype."""
    B, NH, D = q.shape
    KVH = k_pool.shape[1]
    assert D % 32 == 0, "each of the 32 lanes takes head_dim/32 dims"
    out = _kernel(
        inputs=[q, k_pool, v_pool, block_tables, seq_lens, mx.array([scale], dtype=mx.float32)],
        template=[("NH", NH), ("KVH", KVH), ("D", D), ("DPT", D // 32), ("BS", block_size),
                  ("NB", block_tables.shape[1]), ("W", groups)],
        grid=(32 * groups, NH, B),
        threadgroup=(32 * groups, 1, 1),
        output_shapes=[(B, NH, D)],
        output_dtypes=[mx.float32],
    )[0]
    return out.astype(q.dtype)
