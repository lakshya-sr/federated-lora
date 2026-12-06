"""CPU PEFT training on the project's sub-5M language models."""

import json
from collections.abc import Callable, Iterator
from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property
from math import exp

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from tokenizers import Tokenizer
from transformers import AutoTokenizer, GPTNeoConfig, GPTNeoForCausalLM, PreTrainedTokenizerFast

from .adapters import Adapter, Factors
from .dolly import DollyData
from .dolly_batches import DollyBatches
from .simulation import Job, TrainingResult


PARAMETER_LIMIT = 5_000_000
TARGETS = ("q_proj", "v_proj")
PRETRAINED_MODEL = "roneneldan/TinyStories-1M"
MODEL_REVISION = "77f1b168e219585646439073245fe87e56b3023e"
SEQUENCE_LENGTH = 24
BATCH_SIZE = 2
COMPACT_VOCAB = 2048
COMPACT_MODEL = "tinystories-2k"


def _compact_tokenizer(tokenizer: PreTrainedTokenizerFast) -> PreTrainedTokenizerFast:
    spec = json.loads(tokenizer.backend_tokenizer.to_str())
    model = spec["model"]
    vocab = {token: index for token, index in model["vocab"].items() if index < COMPACT_VOCAB}
    merges = [merge.split(" ") if isinstance(merge, str) else merge for merge in model["merges"]]
    model["merges"] = [pair for pair in merges if all(token in vocab for token in (*pair, "".join(pair)))]
    vocab[tokenizer.eos_token] = COMPACT_VOCAB
    model["vocab"] = vocab
    for token in spec["added_tokens"]:
        if token["content"] != tokenizer.eos_token:
            raise ValueError("unexpected special token in the pinned tokenizer")
        token["id"] = COMPACT_VOCAB
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_str(json.dumps(spec)),
        eos_token=tokenizer.eos_token, bos_token=tokenizer.eos_token, pad_token=tokenizer.eos_token,
    )


def _check_parameter_limit(model: torch.nn.Module, stored_factors: int = 0) -> None:
    count = sum(parameter.numel() for parameter in model.parameters()) + stored_factors
    if count >= PARAMETER_LIMIT:
        raise ValueError(f"model has {count:,} parameters; limit is <{PARAMETER_LIMIT:,}")


def _read_adapter(model: torch.nn.Module) -> Adapter:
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


def _load_adapter(model: torch.nn.Module, adapter: Adapter) -> None:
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


def _merge_backbone_delta(model: torch.nn.Module, adapter: Adapter) -> None:
    stored = sum(pair.a.size + pair.b.size for pair in adapter.values())
    _check_parameter_limit(model, stored)
    with torch.no_grad():
        for name, factors in adapter.items():
            weight = model.get_submodule(name).get_base_layer().weight
            if (factors.b.shape[0], factors.a.shape[1]) != weight.shape:
                raise ValueError(f"backbone delta dimensions do not match {name}")
            weight.add_((torch.from_numpy(factors.b) @ torch.from_numpy(factors.a)).to(weight.dtype))


def _set_frozen_precision(model: torch.nn.Module, precision: str) -> None:
    if precision == "fp32":
        return
    # The embeddings and their tied language-model head share one FP16 parameter.
    for parameter in model.parameters():
        if not parameter.requires_grad:
            parameter.data = parameter.data.to(torch.float16)
    if precision == "fp16":
        return

    try:
        from bitsandbytes.nn import LinearNF4, Params4bit
    except ImportError as error:
        raise RuntimeError("NF4 clients require the low-precision extra") from error

    head = model.get_output_embeddings()
    frozen_linears = [
        (parent, name, child)
        for parent in model.modules()
        for name, child in parent.named_children()
        if isinstance(child, torch.nn.Linear) and child is not head and not child.weight.requires_grad
    ]
    for parent, name, layer in frozen_linears:
        quantized = LinearNF4(
            layer.in_features, layer.out_features, bias=layer.bias is not None,
            compute_dtype=torch.float16, compress_statistics=False,
        )
        quantized.weight = Params4bit(
            layer.weight.detach(), requires_grad=False, quant_type="nf4",
            compress_statistics=False, module=quantized,
        )
        quantized.bias = layer.bias
        setattr(parent, name, quantized.to("cpu"))


@dataclass(frozen=True)
class LanguageModel:
    name: str
    seed: int
    data: DollyData | None = None
    max_length: int = 128
    eval_max_examples: int = 64
    learning_rate: float = 0.005

    @cached_property
    def tokenizer(self) -> PreTrainedTokenizerFast:
        if self.name not in ("tinystories", COMPACT_MODEL):
            raise ValueError("Synthetic GPT-Neo uses token IDs without a text tokenizer")
        tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_MODEL, revision=MODEL_REVISION)
        return _compact_tokenizer(tokenizer) if self.name == COMPACT_MODEL else tokenizer

    @cached_property
    def _dolly_batches(self) -> DollyBatches:
        if self.data is None:
            raise ValueError("Dolly training requires prepared splits")
        return DollyBatches(self.data, self.tokenizer, self.max_length)

    @cached_property
    def _compact_backbone(self) -> GPTNeoForCausalLM:
        base = GPTNeoForCausalLM.from_pretrained(PRETRAINED_MODEL, revision=MODEL_REVISION)
        # Keep the pretrained input and output transformer blocks. This model is
        # a compute-controlled testbed, distinct from the full TinyStories pilot.
        blocks = base.transformer.h
        layers = (0, len(blocks) - 1)
        base.transformer.h = torch.nn.ModuleList(blocks[index] for index in layers)
        attention = [base.config.attention_layers[index] for index in layers]
        base.config.num_layers = len(layers)
        base.config.attention_layers = attention
        base.config.attention_types = [[attention, 1]]
        with torch.no_grad():
            eos = base.get_input_embeddings().weight[base.config.eos_token_id].clone()
            embedding = base.resize_token_embeddings(COMPACT_VOCAB + 1, mean_resizing=False)
            embedding.weight[COMPACT_VOCAB].copy_(eos)
            for index, block in enumerate(base.transformer.h):
                attention = block.attn.attention
                attention.layer_id = index
                attention.bias = attention.bias[:, :, :self.max_length, :self.max_length].contiguous()
        base.config.bos_token_id = base.config.eos_token_id = base.config.pad_token_id = COMPACT_VOCAB
        return base

    def _build(self, rank: int) -> torch.nn.Module:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            if self.name == "tinystories":
                base = GPTNeoForCausalLM.from_pretrained(PRETRAINED_MODEL, revision=MODEL_REVISION)
            elif self.name == COMPACT_MODEL:
                base = deepcopy(self._compact_backbone)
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

    def _optimizer(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=self.learning_rate,
        )

    def _train_steps(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        steps: int,
        sample: Callable[[], dict[str, torch.Tensor]],
        progress: Callable[[int], None] | None = None,
    ) -> dict[str, int]:
        model.train()
        input_tokens = supervised_tokens = 0
        for step in range(1, steps + 1):
            batch = sample()
            optimizer.zero_grad()
            model(**batch).loss.backward()
            optimizer.step()
            input_tokens += (
                int(batch["attention_mask"].sum())
                if "attention_mask" in batch
                else batch["input_ids"].numel()
            )
            supervised_tokens += int(batch["labels"][:, 1:].ne(-100).sum())
            if progress is not None:
                progress(step)
        return {"input_tokens": input_tokens, "supervised_tokens": supervised_tokens}

    def _dolly_sampler(
        self, indices: tuple[int, ...], generator: torch.Generator
    ) -> Callable[[], dict[str, torch.Tensor]]:
        def sample() -> dict[str, torch.Tensor]:
            positions = torch.randint(len(indices), (BATCH_SIZE,), generator=generator)
            return self._dolly_batches.batch([indices[position] for position in positions.tolist()])

        return sample

    def _client_model(self, job: Job) -> torch.nn.Module:
        model = self._build(job.profile.rank)
        if job.backbone_delta is not None:
            _merge_backbone_delta(model, job.backbone_delta)
        _set_frozen_precision(model, job.profile.precision)
        _load_adapter(model, job.initial)
        if job.method == "ffa-lora":
            for name, parameter in model.named_parameters():
                if ".lora_A." in name:
                    parameter.requires_grad_(False)
        return model

    def train(
        self, job: Job, progress: Callable[[int], None] | None = None, *,
        training_indices: tuple[int, ...] | None = None,
    ) -> TrainingResult:
        model = self._client_model(job)
        generator = torch.Generator().manual_seed(self.seed + 257 * job.tick + job.profile.client_id)
        if self.data is None:
            examples = self._tokens(job.profile.client_id, job.profile.examples)

            def sample() -> dict[str, torch.Tensor]:
                tokens = examples[torch.randint(len(examples), (BATCH_SIZE,), generator=generator)]
                return {"input_ids": tokens, "labels": tokens}
        else:
            indices = training_indices if training_indices is not None else self.data.clients[job.profile.client_id].train
            sample = self._dolly_sampler(indices, generator)
        counts = self._train_steps(model, self._optimizer(model), job.profile.steps, sample, progress)
        frozen_parameter_bytes = sum(
            parameter.numel() * parameter.element_size()
            for parameter in model.parameters()
            if not parameter.requires_grad
        )
        return TrainingResult(_read_adapter(model), frozen_parameter_bytes=frozen_parameter_bytes, **counts)

    def model_for_inference(self, adapter: Adapter | None = None) -> torch.nn.Module:
        rank = next(iter(adapter.values())).rank if adapter is not None else 8
        model = self._build(rank)
        if adapter is not None:
            _load_adapter(model, adapter)
        return model.eval()

    def evaluate(self, adapter: Adapter, *, full_holdout: bool = False) -> dict[str, float | int]:
        return self._evaluate_model(self.model_for_inference(adapter), full_holdout=full_holdout)

    def _evaluate_model(self, model: torch.nn.Module, *, full_holdout: bool = False) -> dict[str, float | int]:
        model.eval()
        with torch.inference_mode():
            if self.data is None:
                tokens = self._tokens(99, 10)
                loss = model(input_ids=tokens, labels=tokens).loss.item()
                return {"synthetic_loss": loss, "synthetic_perplexity": exp(loss)}
            limit = 0 if full_holdout else self.eval_max_examples
            metrics = self._dolly_metrics(model, self.data.global_validation, "global", limit)
            client_perplexities = []
            for index, split in enumerate(self.data.clients):
                name = f"client_{index}"
                client_metrics = self._dolly_metrics(model, split.validation, name, limit)
                client_perplexities.append(client_metrics[f"{name}_perplexity"])
                metrics.update(client_metrics)
            if client_perplexities:
                metrics["worst_client_perplexity"] = max(client_perplexities)
            return metrics

    def _dolly_metrics(
        self, model: torch.nn.Module, indices: tuple[int, ...], name: str, limit: int,
    ) -> dict[str, float | int]:
        subset = indices[:limit or None]
        batch_size = 16 if self.name == COMPACT_MODEL else BATCH_SIZE
        total = 0
        nll = 0.0
        for offset in range(0, len(subset), batch_size):
            batch = self._dolly_batches.batch(subset[offset:offset + batch_size])
            tokens = int(batch["labels"][:, 1:].ne(-100).sum())
            nll += model(**batch).loss.item() * tokens
            total += tokens
        loss = nll / total
        return {
            f"{name}_loss": loss,
            f"{name}_perplexity": exp(loss),
            f"{name}_validation_tokens": total,
            f"{name}_validation_examples": len(subset),
        }

    def fit_central(
        self, rank: int, ticks: int, steps_per_tick: int, *, full_holdout: bool = False,
    ) -> Iterator[dict]:
        if self.data is None:
            raise ValueError("the centralized reference requires a Dolly dataset")
        model = self._build(rank)
        optimizer = self._optimizer(model)
        pooled = tuple(index for split in self.data.clients for index in split.train)
        generator = torch.Generator().manual_seed(self.seed)
        sample = self._dolly_sampler(pooled, generator)
        yield {"tick": -1, "version": 0, **self._evaluate_model(model)}
        for tick in range(ticks):
            counts = self._train_steps(model, optimizer, steps_per_tick, sample)
            metrics = self._evaluate_model(model)
            if full_holdout and tick == ticks - 1:
                metrics["full_holdout"] = self._evaluate_model(model, full_holdout=True)
            yield {"tick": tick, "version": tick + 1, **counts, **metrics}
