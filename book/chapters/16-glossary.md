# Glossary

| Term | Meaning |
|---|---|
| **argmax** | The index of the largest value: the most likely next token. |
| **async decode** | Describing step n+1 to the GPU before reading step n's token, so the CPU and GPU overlap (Phase 4). |
| **attention** | The layer where each token gathers information from earlier tokens: softmax(q·kᵀ/√d)·v. |
| **bandwidth ceiling** | Memory bandwidth ÷ bytes read per decode step: the fastest one request can decode. |
| **bf16 (bfloat16)** | 16-bit float with float32's range but only ~3 significant digits. The model's native format. |
| **block / block size** | A fixed chunk of the KV pool holding 16 tokens' K/V for every layer (Phase 6). |
| **block table** | A request's list of block ids, in order: token p lives in block_table[p // 16]. |
| **causal mask** | −∞ added to scores for future tokens, so token i only sees tokens ≤ i. |
| **chained hash** | A block's hash covers its tokens and everything before it (Phase 7). |
| **chunked prefill** | Feeding a long prompt over several steps so other users' decoding never stalls (Phase 5). |
| **compute-bound** | Limited by arithmetic speed (prefill). |
| **continuous batching** | Rebuilding the batch every step; finished requests leave and new ones join immediately (Phase 5). |
| **decode** | Generating one token per step per request, reading all cached K/V. |
| **embedding** | The table turning each token id into a 2,048-number vector. |
| **flattened batch** | All requests' new tokens concatenated into one row, so weights are read once (Phase 5). |
| **fp32 (float32)** | 32-bit float, ~7 significant digits; used for strict correctness tests. |
| **fused kernel** | One GPU program doing what would otherwise be several operations, saving memory traffic. |
| **GQA** | Grouped-query attention: 32 query heads share 8 K/V heads, so the KV cache is 4× smaller. |
| **ITL** | Inter-token latency: the gap between streamed tokens a user sees. |
| **kernel** | A program that runs on the GPU. Ours is written in Metal (`engine/paged_attention.py`). |
| **KV cache** | Stored keys and values of past tokens, so they are never recomputed (Phase 3). |
| **lazy evaluation** | MLX builds a graph of operations and runs it only when a value is needed. |
| **logits** | The model's raw score for every vocabulary token at a position. |
| **LRU eviction** | Reusing the least recently used cached block when memory runs out (Phase 7). |
| **memory-bound** | Limited by how fast data can be read (decode). |
| **Metal / SIMD group** | Apple's GPU language; a SIMD group is 32 threads executing together. |
| **MLP (SwiGLU)** | The per-token feed-forward layer: down(silu(gate(x)) · up(x)). |
| **near-tie** | A position where the top two logits are within rounding noise; bf16 may flip it. |
| **online softmax** | Computing softmax·V in one pass with a running max and sum, never storing all scores. |
| **PagedAttention** | Attention that reads K/V directly from scattered blocks via block tables. |
| **preemption** | Evicting a running request when memory runs out; it is recomputed later (Phase 6). |
| **prefill** | Running the whole prompt once to fill the KV cache and get the first token. |
| **prefix caching** | Reusing the cached blocks of identical prompt prefixes across requests (Phase 7). |
| **quantization** | Storing weights in fewer bits (4-bit: scale × q + bias per group of 64) (Phase 9). |
| **ref count** | How many requests currently use a block; at 0 it is free but may stay cached. |
| **residual stream** | The vector that flows through all layers; each sub-layer adds its contribution. |
| **RMSNorm** | Rescaling a vector to unit root-mean-square, times a learned weight. |
| **RoPE** | Rotary position embedding: rotating q and k by position-dependent angles. |
| **safetensors** | The file format the weights are stored in. |
| **sampling** | Picking the next token from probabilities: temperature, top-k, top-p. |
| **SSE** | Server-Sent Events: the `data: {...}` streaming format the OpenAI API uses. |
| **static batching** | Running a fixed batch until all its requests finish. |
| **temperature** | Dividing logits by T: below 1 sharper, above 1 more random, 0 = greedy. |
| **token budget** | Maximum tokens per step (512), capping how long one step can take. |
| **top-k / top-p** | Keep only the k most likely tokens / the smallest set with probability ≥ p. |
| **TTFT** | Time to first token: what the user feels as delay. |
| **watermark** | Free blocks kept in reserve when admitting, so running requests can grow (Phase 6). |
