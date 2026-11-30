# Phase 10: comparing with vLLM on a cloud GPU

**Goal:** measure our engine against the real thing: vLLM, on an NVIDIA GPU.
**Status:** the tooling is ready. Running it needs a cloud GPU account, which isn't available from the Mac.

## The tool is already built

`bench/load_test.py` talks to **any** OpenAI-compatible server, so the same script measures both engines with
the same requests:

```bash
# on the GPU machine
pip install vllm
vllm serve meta-llama/Llama-3.2-1B-Instruct          # needs a Hugging Face token (gated model)

# from anywhere
uv run --group server python bench/load_test.py --base-url http://GPU_HOST:8000/v1 \
    --model meta-llama/Llama-3.2-1B-Instruct --concurrency 1 8 32 128 --save bench/results/vllm.json
```

Our own numbers are saved in `bench/results/load_test_1b.json` for the comparison.

## What to expect, and why

The comparison is mostly about **hardware**, so it's worth predicting before measuring:

| | MacBook Air M4 | e.g. NVIDIA A100 |
|---|---|---|
| Memory bandwidth | ~120 GB/s | ~1,500–2,000 GB/s |
| Single-request decode ceiling (1B bf16) | ~48 tok/s | ~600–800 tok/s |

So vLLM will be much faster in absolute terms. The interesting comparisons are the **ratios**:

- **% of the bandwidth ceiling** for one request. Ours is 78%.
- **Batching gain**: how much throughput grows from 1 to 32 users. Ours is ~14× over HTTP.
- **TTFT under load**: how well the scheduler keeps the first token fast.

Things vLLM has that we don't, which explain the remaining differences:

- **CUDA graphs:** a whole decode step recorded once and replayed, which removes most CPU overhead per step.
- **A prefill attention kernel that reads blocks directly.** Ours reads blocks directly only for decode.
- **Async scheduling**, so the CPU never makes the GPU wait between steps.
- **Years of tuned kernels** for quantized matmuls, sampling and more.

Each one is a natural next project for this engine.
