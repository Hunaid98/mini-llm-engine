
import json
import mlx.core as mx
from pathlib import Path

path = Path("models/Llama-3.2-1B-Instruct")
print(json.dumps(json.loads((path / "config.json").read_text()), indent=2))

weights = mx.load(str(path / "model.safetensors"))
for name, w in sorted(weights.items()):
    if "layers." in name and not name.startswith("model.layers.0."):
        continue  # show layer 0 only; the other layers repeat it
    print(f"{name:55s} {str(w.shape):20s} {w.dtype}")
print(f"\nTotal tensors: {len(weights)}")