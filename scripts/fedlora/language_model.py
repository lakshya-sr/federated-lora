"""CPU PEFT training on the project's two sub-5M language models."""

from dataclasses import dataclass
from math import exp

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import GPTNeoConfig, GPTNeoForCausalLM

from .adapters import Adapter, Factors
from .simulation import Job


PARAMETER_LIMIT = 5_000_000
TARGETS = ("q_proj", "v_proj")
PRETRAINED_MODEL = "roneneldan/TinyStories-1M"
SEQUENCE_LENGTH = 24


def _check_parameter_limit(model: torch.nn.Module) -> None:
    count = sum(parameter.numel() for parameter in model.parameters())
    if count >= PARAMETER_LIMIT:
        raise ValueError(f"model has {count:,} parameters; limit is <{PARAMETER_LIMIT:,}")


def _read_adapter(model: torch.nn.Module) -> Adapter:
    state = get_peft_model_state_dict(model)
    suffix = ".lora_A.weight"
    return {
        key.removesuffix(suffix): Factors(
            value.detach().cpu().float().numpy().copy(),
            state[key.removesuffix(suffix) + ".lora_B.weight"].detach().cpu().float().numpy().copy(),
        )
        for key, value in state.items()
        if key.endswith(suffix)
    }


def _load_adapter(model: torch.nn.Module, adapter: Adapter) -> None:
    state = {
        f"{name}.lora_{factor}.weight": torch.from_numpy(value)
        for name, pair in adapter.items()
        for factor, value in (("A", pair.a), ("B", pair.b))
    }
    expected = get_peft_model_state_dict(model)
    if state.keys() != expected.keys() or any(
        tensor.shape != expected[key].shape for key, tensor in state.items()
    ):
        raise ValueError("dispatched adapter does not match the PEFT model")
    set_peft_model_state_dict(model, state)


@dataclass(frozen=True)
class LanguageModel:
    name: str
    seed: int

    def _build(self, rank: int) -> torch.nn.Module:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            if self.name == "tinystories":
                base = GPTNeoForCausalLM.from_pretrained(PRETRAINED_MODEL)
            else:
                base = GPTNeoForCausalLM(
                    GPTNeoConfig(
                        vocab_size=256,
                        max_position_embeddings=128,
                        hidden_size=64,
                        num_layers=2,
                        num_heads=4,
                        attention_types=[[["global"], 2]],
                        bos_token_id=0,
                        eos_token_id=1,
                        pad_token_id=2,
                    )
                )
            base.config.use_cache = False
            _check_parameter_limit(base)
            model = get_peft_model(
                base,
                LoraConfig(r=rank, lora_alpha=rank, target_modules=list(TARGETS), task_type="CAUSAL_LM"),
            )
            _check_parameter_limit(model)
        return model

    def initial_adapter(self, rank: int) -> Adapter:
        return _read_adapter(self._build(rank))

    def _tokens(self, partition: int, size: int) -> torch.Tensor:
        generator = torch.Generator().manual_seed(self.seed + 1009 * partition)
        starts = torch.randint(0, 253, (size, 1), generator=generator)
        stride = 1 + partition % 5
        return 3 + (starts + stride * torch.arange(SEQUENCE_LENGTH)) % 253

    def train(self, job: Job) -> Adapter:
        model = self._build(job.profile.rank)
        _load_adapter(model, job.initial)
        model.train()
        examples = self._tokens(job.profile.client_id, job.profile.examples)
        generator = torch.Generator().manual_seed(self.seed + 257 * job.tick + job.profile.client_id)
        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad), lr=0.005
        )
        for _ in range(job.profile.steps):
            tokens = examples[torch.randint(len(examples), (2,), generator=generator)]
            optimizer.zero_grad()
            model(input_ids=tokens, labels=tokens).loss.backward()
            optimizer.step()
        return _read_adapter(model)

    def evaluate(self, adapter: Adapter) -> dict[str, float]:
        rank = next(iter(adapter.values())).rank
        model = self._build(rank)
        _load_adapter(model, adapter)
        model.eval()
        tokens = self._tokens(99, 10)
        with torch.inference_mode():
            loss = model(input_ids=tokens, labels=tokens).loss.item()
        return {"synthetic_loss": loss, "synthetic_perplexity": exp(loss)}
