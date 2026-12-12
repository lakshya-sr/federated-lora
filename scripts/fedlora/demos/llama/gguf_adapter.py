"""Write the FP32 Q/V LoRA adapters produced by the NumPy LLaMA trainer."""

from pathlib import Path

import gguf
import numpy as np

from ...adapters import Adapter
from .model import LlamaConfig, PREFIX


def write_adapter(path: Path, config: LlamaConfig, adapter: Adapter) -> None:
    head_dim = config.hidden // config.heads
    projections = {
        f"{PREFIX}model.layers.{layer}.self_attn.{projection}_proj": (f"blk.{layer}.attn_{projection}", rows)
        for layer in range(config.layers)
        for projection, rows in (("q", config.hidden), ("v", config.kv_heads * head_dim))
    }
    if not adapter or adapter.keys() - projections.keys():
        raise ValueError("expected LLaMA Q/V LoRA factors")
    first_a = next(iter(adapter.values())).a
    if first_a.ndim != 2 or first_a.shape[0] == 0:
        raise ValueError("expected a positive LoRA rank")
    rank = first_a.shape[0]

    writer = gguf.GGUFWriter(path, gguf.MODEL_ARCH_NAMES[gguf.MODEL_ARCH.LLAMA])
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_name("Adapter")
    # The NumPy trainer applies B @ A directly, so llama.cpp needs alpha / rank = 1.
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(rank))
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
    for name, factors in adapter.items():
        target, rows = projections[name]
        if factors.a.shape != (rank, config.hidden) or factors.b.shape != (rows, rank):
            raise ValueError(f"incompatible LoRA factor shapes for {name}")
        a = np.ascontiguousarray(factors.a, dtype=np.float32)
        b = np.ascontiguousarray(factors.b, dtype=np.float32)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"non-finite LoRA factors for {name}")
        if target.endswith(".attn_q"):
            # GGUF uses interleaved rotary pairs. Permute the Q output rows in B.
            b = b.reshape(config.heads, 2, head_dim // 2, rank).swapaxes(1, 2).reshape(rows, rank)
        writer.add_tensor(f"{target}.weight.lora_a", a)
        writer.add_tensor(f"{target}.weight.lora_b", b)

    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()
