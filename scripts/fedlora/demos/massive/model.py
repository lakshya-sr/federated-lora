"""Frozen BERT-Tiny with a shared intent head and PEFT query/value adapters."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from ...adapters import Adapter
from ...peft_weights import load_adapter, read_adapter
from ...simulation import Job, TrainingResult


MODEL = "google/bert_uncased_L-2_H-128_A-2"
REVISION = "30b0a37ccaaa32f332884b96992754e246e48c5f"
MAX_LENGTH = 48
BATCH_SIZE = 32
TARGETS = ("query", "value")


class IntentModel:
    def __init__(self, labels: list[str], seed: int, cache: Path):
        self.labels = labels
        self.seed = seed
        self.label_ids = {label: index for index, label in enumerate(labels)}
        for filename in ("config.json", "model.safetensors", "vocab.txt"):
            path = hf_hub_download(MODEL, filename, revision=REVISION, cache_dir=cache)
        pretrained = Path(path).parent
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained)
        self.encoder = AutoModel.from_pretrained(
            pretrained, add_pooling_layer=False, use_safetensors=True,
        ).requires_grad_(False).eval()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.head = nn.Linear(self.encoder.config.hidden_size, len(labels))
        self.head.requires_grad_(False)
        self.parameters = sum(p.numel() for module in (self.encoder, self.head) for p in module.parameters())

    def tokenize(self, texts: list[str]) -> dict[str, torch.Tensor]:
        return dict(self.tokenizer(
            texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt",
        ))

    def batch(self, rows: list[dict]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        return self.tokenize([row["text"] for row in rows]), torch.tensor([
            self.label_ids[row["intent"]] for row in rows
        ])

    @staticmethod
    def features(encoder: nn.Module, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        length = int(inputs["attention_mask"].sum(1).max())
        inputs = {key: value[:, :length] for key, value in inputs.items()}
        hidden = encoder(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1)
        return (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)

    def _evaluation_features(self, encoder: nn.Module, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        order = inputs["attention_mask"].sum(1).argsort()
        features = torch.cat([
            self.features(encoder, {key: value[indices] for key, value in inputs.items()})
            for indices in order.split(64)
        ])
        return features[order.argsort()]

    def fit_head(self, rows: list[dict], path: Path) -> None:
        inputs, targets = self.batch(rows)
        with torch.no_grad():
            features = self._evaluation_features(self.encoder, inputs)
        self.head.requires_grad_(True)
        optimizer = torch.optim.AdamW(self.head.parameters(), lr=0.015)
        generator = torch.Generator().manual_seed(self.seed)
        for _ in range(12):
            for indices in torch.randperm(len(targets), generator=generator).split(64):
                optimizer.zero_grad()
                F.cross_entropy(self.head(features[indices]), targets[indices]).backward()
                optimizer.step()
        self.head.requires_grad_(False)
        np.savez(path, **{key: value.detach().numpy() for key, value in self.head.state_dict().items()})

    def load_head(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as payload:
            self.head.load_state_dict({key: torch.from_numpy(payload[key]) for key in ("weight", "bias")})

    def _build(self, rank: int) -> nn.Module:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            model = get_peft_model(
                deepcopy(self.encoder),
                LoraConfig(r=rank, lora_alpha=rank, target_modules=list(TARGETS), task_type="FEATURE_EXTRACTION"),
            )
        if self.parameters + sum(p.numel() for p in model.parameters() if p.requires_grad) >= 5_000_000:
            raise ValueError("BERT-Tiny with LoRA exceeds the demo's 5M parameter limit.")
        return model

    def initial_adapter(self, rank: int) -> Adapter:
        return read_adapter(self._build(rank))

    def train(
        self, job: Job, data: tuple[dict[str, torch.Tensor], torch.Tensor], seed: int, progress=None,
    ) -> TrainingResult:
        encoder = self._build(job.profile.rank)
        load_adapter(encoder, job.initial)
        encoder.train()
        inputs, targets = data
        observed = torch.unique(targets, sorted=True)
        local_targets = torch.searchsorted(observed, targets)
        torch.manual_seed(seed + job.tick)
        generator = torch.Generator().manual_seed(seed + job.tick)
        optimizer = torch.optim.AdamW((p for p in encoder.parameters() if p.requires_grad), lr=0.002)
        token_count = example_count = 0
        for step in range(1, job.profile.steps + 1):
            indices = torch.randint(len(targets), (min(BATCH_SIZE, len(targets)),), generator=generator)
            tokens = {key: value[indices] for key, value in inputs.items()}
            optimizer.zero_grad()
            logits = self.head(self.features(encoder, tokens))
            # Balance learning within the local label set with the shared prediction scale.
            local_loss = F.cross_entropy(logits[:, observed], local_targets[indices])
            global_loss = F.cross_entropy(logits, targets[indices])
            (0.8 * local_loss + 0.2 * global_loss).backward()
            optimizer.step()
            token_count += int(tokens["attention_mask"].sum())
            example_count += len(indices)
            if progress is not None:
                progress(step)
        return TrainingResult(
            read_adapter(encoder), input_tokens=token_count, supervised_tokens=example_count,
            frozen_parameter_bytes=self.parameters * 4,
        )

    @torch.no_grad()
    def logits(self, inputs: dict[str, torch.Tensor], adapter: Adapter | None = None) -> torch.Tensor:
        encoder = self.encoder
        if adapter is not None:
            encoder = self._build(next(iter(adapter.values())).rank).eval()
            load_adapter(encoder, adapter)
        return self.head(self._evaluation_features(encoder, inputs))

    def predict(self, text: str, adapter: Adapter | None = None) -> list[dict]:
        probabilities, indices = self.logits(self.tokenize([text]), adapter).softmax(dim=-1)[0].topk(5)
        return [{"label": self.labels[index], "probability": probability}
                for probability, index in zip(probabilities.tolist(), indices.tolist(), strict=True)]


def scores(logits: torch.Tensor, targets: torch.Tensor) -> dict:
    return {
        "accuracy": float((logits.argmax(1) == targets).float().mean()),
        "loss": float(F.cross_entropy(logits, targets)),
        "count": len(targets),
    }
