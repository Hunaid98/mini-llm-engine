# Lessons learned

The same few lessons came up in phase after phase. They're collected here because they apply to any
performance-sensitive ML code, not just this engine.

## Lessons about correctness

**1. Judge bf16 by predictions, and prove correctness in float32.**
bf16 keeps about 3 significant digits. Two correct implementations that do operations in a different order differ
by up to ~1.0 on logits around 25–40. So every test has two halves:

- **float32, strict:** results must match to ~1e-4 and every argmax must agree. This proves the math is the same.
- **bf16, noise-aware:** an argmax may only disagree where the reference's top two are a **near-tie**.

**2. When outputs differ, find the exact token and look at the margin.** This happened in Phases 1, 3, 4, 6
and 8. Each time the cause was a near-tie (two candidates 0.125–0.3 apart, one or two bf16 steps). It was checked
every time, never assumed, because the same symptom could just as well have been a bug.

**3. A big difference in float32 is always a bug.** In Phase 3 the logits were off by 40 even in float32: keys
and values pointed at the same array. Rounding can't do that.

**4. Test data structures on their own first.** The small `KVCache` test failed by itself and pointed straight at
the bug, before any model debugging was needed.

**5. A test must prove the scenario it names actually happened.** Three tests passed while not testing their
subject: block reuse (the pool was too big for reuse to happen), preemption (the pool was exactly big enough),
and a top-k check that could never fail. Each now *requires* evidence: `reused=True`, `preemptions > 0`, a real
comparison.

**6. A wrong cache doesn't crash.** A broken KV cache, mask or position still produces fluent-looking text for
a while. Only comparing numbers catches it.

## Lessons about performance

**7. Know the ceiling.** Decode can't beat bandwidth ÷ bytes per step. Knowing it was ~48 tok/s told us that
the single-request engine was already close (78%), and that the next big gain had to come from batching.

**8. Measure across sizes.** At 128 tokens our attention looked fine. At 2,048 it used 1.1 GB extra memory
and was the biggest problem.

**9. Change one thing at a time, and check correctness before counting speed.** `gap_analysis.py` added
optimisations one by one and verified logits each time. That attributed the whole gap to three causes.

**10. Elegant designs need the right kernel.** The first paged attention was *slower* than the simple version,
because it copied every request's history on every step. Paging is first a memory-management idea; its speed came
from writing a kernel that reads the blocks in place.

**11. Look inside surprises.** "8 → 16 requests gains only 7%" turned out to be two separate causes: an MLX
matmul kernel switch at about 16 rows, and our per-request attention loop.

## Every bug, in one table

| Phase | Symptom | Cause | Fix |
|---|---|---|---|
| 1 | Logits off by 1.0, one argmax mismatch | bf16 rounding at a near-tie | fp32 comparison; near-tie-aware test |
| 1 | Session crashed | Two float32 models in one process (~10 GB) | One model per process |
| 1 | Tokenizer returned text | `apply_chat_template` returned a string in this version | `tokenize=False`, then `encode(add_special_tokens=False)` |
| 2 | A top-k test could never fail | The test itself was written wrong | Replaced with a real comparison |
| 2 | Test crashed building arrays | `mx.array` of a list of numpy arrays | Build from one numpy array |
| 3 | Logits off by 40 in float32 | Keys and values were the same buffer | Two separate `mx.zeros` buffers |
| 3 | Cached vs uncached text split at token 194 | Near-tie (0.125) | Verified the margin |
| 4 | bf16 chunked-prefill flip, margin 0.312 | Both logits drifted together | Reasoned threshold of 0.5; fp32 stays strict |
| 5 | 8 → 16 requests gave only +7% | MLX matmul kernel switch + per-request attention loop | Measured; fixed by the paged kernel later |
| 6 | `reused=False` | Pool too big for reuse | Exact pool size; require reuse |
| 6 | 0 preemptions in the preemption test | 12 blocks were exactly enough | Computed real needs; 7 blocks |
| 6 | Paged slower than contiguous | Gather copied ~1 GB per step | Our Metal PagedAttention kernel |
| 8 | Server hung: "no Stream(gpu, 0)" | MLX streams are per thread; lazy arrays from the main thread | Build the engine inside its thread; errors reach clients |
| 8 | Streaming ≠ non-streaming | Cached vs uncached prefill near-tie | Warm the cache so both take the same path |
| 8 | `httpx` missing | This `openai` version uses `httpx2`; `uv run` dropped the server group | Use `httpx2`; always `--group server` |

## Lessons about the tools

- **MLX is lazy.** Nothing runs until a value is needed. That enabled async decode (describe step n+1 while
  step n runs), but it also means arrays remember the thread (stream) they were created on.
- **MLX slice assignment is in place.** `a = b = zeros(); a[...] = x` changes `b` too.
- **`uv run` re-syncs the environment** to the default dependency groups. Use `--group server` for anything
  that needs FastAPI or the OpenAI client.
