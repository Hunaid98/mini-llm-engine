# Phase 0: Setup and baseline

- Mac: MacBook Air M4, 16 GB, 8-core GPU
- Dev model: Llama 3.2 1B Instruct (bf16)
- Final model: Llama 3.1 8B Instruct, 4-bit

## Baseline (mlx-lm)
- Prompt tokens/sec:
- Generation tokens/sec:
- Peak memory:

## Notes
- Prompt tokens/sec: 19.2 (first run, includes warm-up)
- Generation tokens/sec: 37.6 (~78% of the 48 tok/s bandwidth ceiling)
- Peak memory: 2.54 GB
