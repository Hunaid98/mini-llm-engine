"""Checks that MLX is installed and running on the Apple GPU."""
import time
import mlx.core as mx

print(f"MLX version:    {mx.__version__}")
print(f"Default device: {mx.default_device()}")

a = mx.random.normal((4096, 4096))
b = mx.random.normal((4096, 4096))
mx.eval(a @ b)  # warm-up
start = time.perf_counter()
for _ in range(10):
    mx.eval(a @ b)
elapsed = time.perf_counter() - start
tflops = 10 * 2 * 4096**3 / elapsed / 1e12
print(f"4096x4096 matmul: {elapsed / 10 * 1000:.1f} ms each, about {tflops:.2f} TFLOPS")
print("MLX is working on the GPU." if "gpu" in str(mx.default_device()) else "Warning: not on GPU.")
