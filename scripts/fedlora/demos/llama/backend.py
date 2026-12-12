"""Use the frozen LLaMA model for the existing local-job contract."""

from functools import partial
from math import exp, isfinite
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from ...adapters import Adapter, Factors
from ...dolly import DollyData
from ...dolly_tokens import DollyTokens
from ...simulation import Job, TrainingResult
from .model import LlamaModel, PREFIX


class AdamW:
    def __init__(self, rate):
        self.rate = rate
        self.moments = {}
        self.step = 0

    def update(self, adapter, gradients, *, fixed_a=False):
        self.step += 1
        rate = self.rate / (1 - 0.9 ** self.step)
        correction = (1 - 0.999 ** self.step) ** 0.5
        for name, factors in adapter.items():
            grad = gradients[name]
            pairs = (("b", factors.b, grad.b),) if fixed_a else (
                ("a", factors.a, grad.a), ("b", factors.b, grad.b),
            )
            for side, values, slope in pairs:
                key = (name, side)
                if key not in self.moments:
                    self.moments[key] = np.zeros_like(values), np.zeros_like(values)
                first, second = self.moments[key]
                first += (slope - first) * 0.1
                second *= 0.999
                second += 0.001 * slope * slope
                values *= 1 - self.rate * 0.01
                values -= rate * first / (np.sqrt(second) / correction + 1e-8)


class LlamaTrainer:
    def __init__(self, directory: Path, seed: int, data: DollyData, max_length: int,
                 eval_max_examples: int, learning_rate: float):
        self.model = LlamaModel(directory)
        if not 16 <= max_length <= self.model.config.context or eval_max_examples < 0:
            raise ValueError(f"expected sequence length 16–{self.model.config.context} and nonnegative evaluation budget")
        if not isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning rate must be positive and finite")
        tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokens = DollyTokens(
            data, lambda text: tokenizer.encode(text, add_special_tokens=False).ids,
            self.model.config.eos, max_length,
        )
        self.seed, self.data = seed, data
        self.learning_rate, self.eval_max_examples = learning_rate, eval_max_examples

    def initial_adapter(self, rank):
        return self.model.initial_adapter(self.seed, rank)

    def train(self, job: Job, progress=None, *, training_indices=None):
        if job.profile.precision != "fp32":
            raise ValueError("the NumPy LLaMA trainer requires fp32 clients")
        weights = self.model.weights
        if job.backbone_delta is not None:
            weights = weights.copy()
            for key, factors in job.backbone_delta.items():
                name = key.removeprefix(PREFIX) + ".weight"
                weights[name] = weights[name] + factors.b @ factors.a
        adapter = {name: Factors(pair.a.copy(), pair.b.copy()) for name, pair in job.initial.items()}
        indices = self.data.clients[job.profile.client_id].train if training_indices is None else training_indices
        rng = np.random.default_rng(self.seed + 257 * job.tick + job.profile.client_id)
        optimizer = AdamW(self.learning_rate)
        inputs = supervised = 0
        for step in range(1, job.profile.steps + 1):
            batch = self.tokens.batch([indices[i] for i in rng.integers(len(indices), size=2)])
            _, grads = self.model.loss(batch, adapter, backward=True, weights=weights)
            optimizer.update(adapter, grads, fixed_a=job.method == "ffa-lora")
            inputs += int(batch["attention_mask"].sum())
            supervised += int(np.count_nonzero(batch["labels"][:, 1:] != -100))
            if progress is not None:
                progress(step)
        frozen = self.model.frozen_bytes
        if job.method == "ffa-lora":
            frozen += sum(pair.a.nbytes for pair in adapter.values())
        return TrainingResult(adapter, inputs, supervised, frozen)

    def evaluate(self, adapter: Adapter, *, full_holdout=False):
        limit = None if full_holdout else self.eval_max_examples or None
        splits = [("global", self.data.global_validation)]
        splits.extend((f"client_{i}", split.validation) for i, split in enumerate(self.data.clients))
        metrics = {}
        worst = []
        for name, indices in splits:
            selected = indices[:limit]
            total, nll = 0, 0.0
            for batch in self.tokens.budgeted_batches(selected, max_tokens=256, max_examples=8):
                count = int(np.count_nonzero(batch["labels"][:, 1:] != -100))
                loss, _ = self.model.loss(batch, adapter)
                nll += count * loss
                total += count
            loss = nll / total
            ppl = exp(loss)
            metrics.update({
                f"{name}_loss": loss, f"{name}_perplexity": ppl,
                f"{name}_validation_tokens": total, f"{name}_validation_examples": len(selected),
            })
            if name != "global":
                worst.append(ppl)
        if worst:
            metrics["worst_client_perplexity"] = max(worst)
        return metrics

    def backend(self, *, local_shard=False):
        from ...backends import Backend

        train = self.train
        if local_shard:
            train = partial(train, training_indices=tuple(range(len(self.data.rows))))
        return Backend(
            self.initial_adapter, train, self.evaluate, tuple(len(split.train) for split in self.data.clients),
            evaluate_full=partial(self.evaluate, full_holdout=True),
        )
