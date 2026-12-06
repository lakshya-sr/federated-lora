"""Convert PEFT LoRA weights to and from the federated adapter format."""

import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict

from .adapters import Adapter, Factors


def read_adapter(model: torch.nn.Module) -> Adapter:
    state = get_peft_model_state_dict(model, save_embedding_layers=False)
    suffix = ".lora_A.weight"
    return {
        key.removesuffix(suffix): Factors(
            value.detach().cpu().float().numpy().copy(),
            state[key.removesuffix(suffix) + ".lora_B.weight"].detach().cpu().float().numpy().copy(),
        )
        for key, value in state.items()
        if key.endswith(suffix)
    }


def load_adapter(model: torch.nn.Module, adapter: Adapter) -> None:
    state = {
        f"{name}.lora_{factor}.weight": torch.from_numpy(value)
        for name, pair in adapter.items()
        for factor, value in (("A", pair.a), ("B", pair.b))
    }
    expected = get_peft_model_state_dict(model, save_embedding_layers=False)
    if state.keys() != expected.keys() or any(
        tensor.shape != expected[key].shape for key, tensor in state.items()
    ):
        raise ValueError("dispatched adapter does not match the PEFT model")
    set_peft_model_state_dict(model, state)
