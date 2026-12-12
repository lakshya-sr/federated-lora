"""Full TinyStories training and evaluation for interactive demos."""

from dataclasses import dataclass
from functools import cached_property

import torch
from torch.nn.functional import cross_entropy

from ..adapters import Adapter, project
from ..language_model import LanguageModel
from ..peft_weights import load_adapter, read_adapter
from ..simulation import Job
from ..telemetry import startup_stage


@dataclass(frozen=True)
class TinyStoriesDemo(LanguageModel):
    profile_role: str = ""

    def _build(self, rank: int) -> torch.nn.Module:
        with startup_stage(self.profile_role, "model-build"):
            return super()._build(rank)

    @cached_property
    def _models(self) -> dict[str, tuple[tuple, torch.nn.Module]]:
        return {}

    @cached_property
    def _initial_adapters(self) -> dict[int, Adapter]:
        return {}

    def initial_adapter(self, rank: int) -> Adapter:
        if rank not in self._initial_adapters:
            if "evaluation" not in self._models:
                self._initial_adapters[rank] = read_adapter(self._evaluation_model(rank))
            else:
                self._initial_adapters[rank] = super().initial_adapter(rank)
        return project(self._initial_adapters[rank], rank)

    def _evaluation_model(self, rank: int) -> torch.nn.Module:
        cached = self._models.get("evaluation")
        if cached is None or cached[0] != (rank,):
            self._models["evaluation"] = ((rank,), self._build(rank))
        return self._models["evaluation"][1]

    def _client_model(self, job: Job) -> torch.nn.Module:
        if job.method == "flora" or job.backbone_delta is not None:
            return super()._client_model(job)
        key = (job.profile.rank, job.profile.precision, job.method == "ffa-lora")
        cached = self._models.get("training")
        if cached is None or cached[0] != key:
            model = super()._client_model(job)
            self._models["training"] = (key, model)
            return model
        model = cached[1]
        load_adapter(model, job.initial)
        return model

    def _batch_loss(self, model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        base = model.get_base_model()
        hidden = base.transformer(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False,
            return_dict=True,
        ).last_hidden_state
        # Position t predicts the label at t + 1. Prompt and padding labels are masked.
        targets = batch["labels"][:, 1:]
        supervised = targets.ne(-100)
        logits = base.get_output_embeddings()(hidden[:, :-1][supervised])
        return cross_entropy(logits.float(), targets[supervised]).to(hidden.dtype)

    def _evaluation_batches(self, indices: tuple[int, ...]):
        return self._dolly_batches.budgeted_batches(indices, max_tokens=256, max_examples=8)

    def evaluate(self, adapter: Adapter, *, full_holdout: bool = False) -> dict[str, float | int]:
        rank = next(iter(adapter.values())).rank
        model = self._evaluation_model(rank)
        with startup_stage(self.profile_role, "evaluation"):
            load_adapter(model, adapter)
            return self._evaluate_model(model, full_holdout=full_holdout)
