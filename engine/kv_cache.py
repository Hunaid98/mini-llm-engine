"""Phase 3: simple per-layer KV cache (prefill + decode).
Phase 6: replace with a paged cache - block pool, block tables, allocator.
Phase 7: prefix caching with block hashing, reference counts and LRU eviction.

Why a cache: a token's key and value in a layer depend only on that token and
the tokens BEFORE it. Once computed they never change. So we compute them once,
store them, and each new step only computes K/V for the one new token.

What we store, per layer: keys and values AFTER RoPE (position already baked in)
and BEFORE the GQA expansion (8 KV heads, not 32 -> 4x less memory).
Explanation: notes/03-kv-cache.md
"""
import mlx.core as mx


class KVCache:
    """Keys/values of one layer, shape (B, n_kv_heads, capacity, head_dim).

    Growth strategy: preallocate in chunks of `step` tokens.
    The naive version - concatenate([old, new]) every step - copies the WHOLE
    cache each token: generating n tokens copies 1 + 2 + ... + n = O(n^2) data.
    With chunks we only reallocate once every 256 tokens and otherwise write
    the new token into a free slot.
    """

    step = 256

    def __init__(self):
        self.keys = None
        self.values = None
        self.offset = 0            # tokens stored so far = position of the next token

    def update(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
        """Append k, v (B, n_kv, L_new, d); return all keys/values so far (B, n_kv, offset, d)."""
        B, n_kv, L_new, d = k.shape
        prev = self.offset

        if self.keys is None or prev + L_new > self.keys.shape[2]:
            # Not enough room: round the new capacity up to a whole number of chunks.
            new_cap = ((prev + L_new + self.step - 1) // self.step) * self.step
            # Two SEPARATE buffers. (`self.keys = self.values = zeros` would make
            # them the same array, and in-place writes to values would overwrite keys.)
            new_k = mx.zeros((B, n_kv, new_cap, d), dtype=k.dtype)
            new_v = mx.zeros((B, n_kv, new_cap, d), dtype=v.dtype)
            if prev > 0:
                new_k[..., :prev, :] = self.keys[..., :prev, :]       # copy old tokens over
                new_v[..., :prev, :] = self.values[..., :prev, :]
            self.keys, self.values = new_k, new_v

        # Write the new tokens into their slots.
        self.keys[..., prev : prev + L_new, :] = k
        self.values[..., prev : prev + L_new, :] = v
        self.offset += L_new
        # Return only the filled part (the rest of the buffer is empty zeros).
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]

    @property
    def nbytes(self) -> int:
        """Bytes actually used by stored tokens (not the empty reserve)."""
        if self.keys is None:
            return 0
        B, n_kv, _, d = self.keys.shape
        return 2 * B * n_kv * self.offset * d * self.keys.itemsize


def make_cache(num_layers: int) -> list[KVCache]:
    """One independent cache per transformer layer."""
    return [KVCache() for _ in range(num_layers)]


# ===========================================================================
# Phase 6: paged KV cache
# ===========================================================================
# Problem with KVCache above when serving many users:
#   - each request reserves its own growing buffer -> memory fragments, and we
#     can't know in advance how much is free, so max_num_seqs is a guess
#   - attention must run once PER REQUEST (each has its own separate buffer)
#
# Paged cache (vLLM's PagedAttention idea, borrowed from OS virtual memory):
#   - ONE big preallocated pool per layer, cut into fixed blocks of 16 tokens
#   - each request owns a BLOCK TABLE: the list of block ids holding its tokens,
#     in order. Blocks don't have to be next to each other ("pages").
#   - token at position p of a request lives in slot
#         block_table[p // 16] * 16 + p % 16
#   - blocks are handed out one at a time as a request grows and returned
#     the moment it finishes -> no fragmentation, exact free-memory accounting
from collections import deque
from dataclasses import dataclass

import numpy as np


class BlockAllocator:
    """Free list of block ids. allocate() pops one, free() returns them."""

    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        self.free_ids = deque(range(num_blocks))

    @property
    def num_free(self) -> int:
        return len(self.free_ids)

    def allocate(self) -> int:
        if not self.free_ids:
            raise MemoryError("KV cache is full")
        return self.free_ids.popleft()

    def free(self, block_ids: list[int]):
        self.free_ids.extend(block_ids)


class PagedKVCache:
    """The block pool for all layers.

    k[layer], v[layer]: (num_blocks * block_size, n_kv_heads, head_dim)
    i.e. a flat array of token SLOTS; block b owns slots b*bs .. b*bs+bs-1.
    """

    def __init__(self, num_layers: int, n_kv_heads: int, head_dim: int,
                 num_blocks: int, block_size: int = 16, dtype=mx.bfloat16, prefix_caching: bool = False):
        self.block_size = block_size
        self.num_blocks = num_blocks
        shape = (num_blocks * block_size, n_kv_heads, head_dim)
        self.k = [mx.zeros(shape, dtype=dtype) for _ in range(num_layers)]
        self.v = [mx.zeros(shape, dtype=dtype) for _ in range(num_layers)]
        mx.eval(self.k, self.v)                      # reserve the memory now, like vLLM does
        # Phase 7: the prefix-caching allocator adds ref counts, hashes and LRU eviction
        self.prefix_caching = prefix_caching
        self.allocator = PrefixCachingAllocator(num_blocks) if prefix_caching else BlockAllocator(num_blocks)

    @staticmethod
    def bytes_per_block(num_layers, n_kv_heads, head_dim, block_size=16, itemsize=2) -> int:
        return num_layers * 2 * n_kv_heads * head_dim * block_size * itemsize

    @classmethod
    def from_memory(cls, args, gb: float, block_size: int = 16, prefix_caching: bool = False) -> "PagedKVCache":
        """As many blocks as fit in `gb` gigabytes (vLLM: gpu_memory_utilization)."""
        per_block = cls.bytes_per_block(args.num_hidden_layers, args.num_key_value_heads,
                                        args.head_dim, block_size)
        return cls(args.num_hidden_layers, args.num_key_value_heads, args.head_dim,
                   int(gb * 1e9 // per_block), block_size, prefix_caching=prefix_caching)

    def blocks_needed(self, cached: int, new: int, have: int) -> int:
        """Extra blocks a request needs to grow from `cached` to `cached + new` tokens."""
        total = -(-(cached + new) // self.block_size)          # ceil division
        return max(0, total - have)


@dataclass
class PagedMetadata:
    """Everything attention needs for one step - built ONCE, shared by all 16 layers.

    The batch is flattened: T new tokens from N sequences, back to back.
    K/V are read from the pool by WHOLE BLOCKS (one 16-token chunk per index):
    2.5x faster than gathering token by token (measured, notes/06-paged-kv-cache.md).
    """
    block_size: int
    positions: mx.array        # (T,)   position of each new token in its own sequence (for RoPE)
    slot_mapping: mx.array     # (T,)   pool slot where each new token's K/V is written
    # decode group: sequences feeding exactly 1 token -> ONE attention call for all of them
    dec_rows: mx.array         # (Bd,)  which of the T tokens are decode tokens
    dec_blocks: mx.array       # (Bd, nb_max) int32 block tables, padded with block 0
    dec_lens: mx.array         # (Bd,) int32 tokens each decode request attends to (incl. the new one)
    dec_mask: mx.array         # (Bd, 1, 1, nb_max * block_size) 0 for real tokens, -inf for padding
    # prefill chunks: few per step, attention per chunk
    prefills: list             # [(row_start, L, block ids (nb,), S, causal mask (L, S))]
    out_order: mx.array        # (T,) put [decode outputs, prefill outputs] back in token order
    last_rows: mx.array        # (N,)  row of each sequence's last new token (predicts the next)


def build_paged_metadata(lens: list[int], cached: list[int], block_tables: list[list[int]],
                         block_size: int) -> PagedMetadata:
    """lens[i]: new tokens of sequence i this step; cached[i]: tokens already in its cache."""
    def slots(table, start, stop):
        p = np.arange(start, stop)
        return np.asarray(table)[p // block_size] * block_size + p % block_size

    positions, slot_mapping, last_rows = [], [], []
    dec_rows, dec_tables, dec_lens, prefills, order_dec, order_pf = [], [], [], [], [], []
    row = 0
    for L, c, table in zip(lens, cached, block_tables):
        S = c + L                                               # history incl. the new tokens
        nb = -(-S // block_size)
        positions.append(np.arange(c, S))
        slot_mapping.append(slots(table, c, S))
        if L == 1:
            dec_rows.append(row)
            dec_tables.append(table[:nb])
            dec_lens.append(S)
            order_dec.append(row)
        else:
            i = np.arange(c, S)[:, None]
            j = np.arange(S)[None, :]
            mask = mx.array(np.where(j > i, -np.inf, 0.0).astype(np.float32)).astype(mx.bfloat16)
            prefills.append((row, L, mx.array(table[:nb]), S, mask))
            order_pf.extend(range(row, row + L))
        row += L
        last_rows.append(row - 1)

    nb_max = max((len(t) for t in dec_tables), default=1)
    blocks = np.zeros((len(dec_tables), nb_max), dtype=np.int64)
    mask = np.full((len(dec_tables), 1, 1, nb_max * block_size), -np.inf, dtype=np.float32)
    for b, (t, S) in enumerate(zip(dec_tables, dec_lens)):
        blocks[b, : len(t)] = t
        mask[b, ..., :S] = 0.0                                  # padding (rest of last block + extra blocks) stays -inf

    concat_order = order_dec + order_pf                         # order in which outputs are produced
    out_order = np.argsort(np.asarray(concat_order))            # inverse permutation
    return PagedMetadata(
        block_size=block_size,
        positions=mx.array(np.concatenate(positions)),
        slot_mapping=mx.array(np.concatenate(slot_mapping)),
        dec_rows=mx.array(dec_rows, dtype=mx.int32),
        dec_blocks=mx.array(blocks.astype(np.int32)),
        dec_lens=mx.array(np.asarray(dec_lens, dtype=np.int32)),
        dec_mask=mx.array(mask).astype(mx.bfloat16),
        prefills=prefills,
        out_order=mx.array(out_order),
        last_rows=mx.array(last_rows),
    )


# ===========================================================================
# Phase 7: prefix caching - share identical prompt prefixes between requests
# ===========================================================================
# Every full block gets a hash that depends on its tokens AND everything before it:
#     h_0 = hash(None, tokens[0:16]),  h_1 = hash(h_0, tokens[16:32]), ...
# So two blocks have the same hash only if the WHOLE prefix up to them is identical
# (the same 16 tokens after a different history give a different K/V, and a different hash).
#
# A new request looks up its block hashes; every hit is reused (reference count + 1)
# and those tokens are never computed. Finished requests leave their blocks in the
# cache (reference count 0) until the memory is needed: least recently used first.
from collections import OrderedDict


def block_hashes(tokens: list[int], block_size: int, start_hash=None, start_block: int = 0) -> list:
    """Chained hashes of every FULL block of `tokens`, from block `start_block` on."""
    out, h = [], start_hash
    for b in range(start_block, len(tokens) // block_size):
        h = hash((h, tuple(tokens[b * block_size: (b + 1) * block_size])))
        out.append(h)
    return out


class PrefixCachingAllocator(BlockAllocator):
    """BlockAllocator + reference counts + a hash -> block table + LRU eviction.

    Block states:
        in use        ref_count > 0   (one or more requests point at it)
        free, cached  ref_count = 0, still registered under its hash -> can be revived
        free, empty   ref_count = 0, no hash
    Free blocks wait in an LRU queue; empty ones are handed out before cached ones,
    and among cached ones the least recently used is evicted first.
    """

    def __init__(self, num_blocks: int):
        super().__init__(num_blocks)
        self.free_ids = OrderedDict((b, None) for b in range(num_blocks))   # front = evict first
        self.ref_count = [0] * num_blocks
        self.block_hash: list = [None] * num_blocks
        self.cached: dict = {}                      # hash -> block id
        self.hits = self.queries = self.evictions = 0

    @property
    def num_free(self) -> int:
        return len(self.free_ids)

    def allocate(self) -> int:
        if not self.free_ids:
            raise MemoryError("KV cache is full")
        b, _ = self.free_ids.popitem(last=False)                # least recently used / empty first
        if self.block_hash[b] is not None:                      # evict: forget its old content
            del self.cached[self.block_hash[b]]
            self.block_hash[b] = None
            self.evictions += 1
        self.ref_count[b] = 1
        return b

    def free(self, block_ids: list[int]):
        for b in block_ids:
            self.ref_count[b] -= 1
            if self.ref_count[b] == 0:
                self.free_ids[b] = None
                if self.block_hash[b] is None:
                    self.free_ids.move_to_end(b, last=False)    # empty: reuse these first
                # cached: stays at the back = most recently used, evicted last

    def lookup(self, h) -> int | None:
        """A cached block with this hash, now owned by one more request (or None)."""
        self.queries += 1
        b = self.cached.get(h)
        if b is None:
            return None
        self.hits += 1
        if self.ref_count[b] == 0:
            del self.free_ids[b]                                # revive it from the free queue
        self.ref_count[b] += 1
        return b

    def register(self, b: int, h):
        """Block b is now full with the content described by h: make it findable."""
        if self.block_hash[b] is None and h not in self.cached:
            self.block_hash[b] = h
            self.cached[h] = b
