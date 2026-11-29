"""Phase 1: load safetensors weights from models/ and map their names onto model.py.
Phase 9: also load 4-bit quantized checkpoints (e.g. mlx-community/...-4bit).

Our module attribute names mirror the checkpoint keys, e.g.
    model.layers.0.self_attn.q_proj.weight  ->  llama.model.layers[0].self_attn.q_proj.weight
so the mapping is 1:1 and load_weights(strict=True) catches any mismatch.

Quantized checkpoints store, for every quantized layer:
    weight  packed integers (8 four-bit values per uint32)
    scales  one float per group of `group_size` weights
    biases  one float per group
    real weight ~= scale * q + bias        (q = the 4-bit integer, 0..15)
config.json says {"quantization": {"group_size": 64, "bits": 4}}. Before loading,
every layer that HAS scales in the file is swapped for its quantized version
(nn.QuantizedLinear / nn.QuantizedEmbedding), whose matmul unpacks on the fly.
"""
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from transformers import AutoTokenizer

from engine.model import Llama, ModelArgs


def build_model(args: ModelArgs, weights: dict, quantization: dict | None = None, fast: bool = True) -> Llama:
    model = Llama(args, fast=fast)
    if args.tie_word_embeddings:
        weights.pop("lm_head.weight", None)              # some checkpoints include a copy
    if quantization:
        # Quantize exactly the layers the checkpoint quantized (those with .scales).
        nn.quantize(model, group_size=quantization["group_size"], bits=quantization["bits"],
                    class_predicate=lambda path, m: f"{path}.scales" in weights)
    # strict=True: error on any missing or unexpected key or wrong shape
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())                          # actually load into memory now
    model.eval()
    return model


def load_model(model_path: str | Path = "models/Llama-3.2-1B-Instruct", fast: bool = True):
    """fast=True: fused kernels (default for serving). fast=False: hand-written reference ops."""
    model_path = Path(model_path)
    args = ModelArgs.from_config(model_path)
    config = json.loads((model_path / "config.json").read_text())
    quantization = config.get("quantization") or config.get("quantization_config")

    weights = {}
    for f in sorted(model_path.glob("*.safetensors")):   # 1B: one file, 8B: several shards
        weights.update(mx.load(str(f)))

    model = build_model(args, weights, quantization, fast)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    return model, tokenizer
