"""A pretrained text encoder and frozen classifier head with LoRA on the projection."""

from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path
import re
from zlib import crc32

import numpy as np

from ...adapters import Adapter, Factors
from ...simulation import Job, TrainingResult
from .data import LABELS, Row, source_data

MODEL = "incident-classifier"
FEATURES = 1024
HIDDEN = 32
PARAMETERS = FEATURES * HIDDEN + HIDDEN + len(LABELS) * (HIDDEN + 1)
LAYER = "text_projection"
TOKEN = re.compile(r"[a-z0-9]+")


@lru_cache(maxsize=4096)
def features(text: str) -> np.ndarray:
    tokens = TOKEN.findall(text.lower())
    vector = np.zeros(FEATURES, dtype=np.float32)
    for term in tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]:
        fingerprint = crc32(term.encode())
        vector[fingerprint % FEATURES] += 1 if fingerprint & (1 << 31) else -1
    return vector / max(1.0, np.linalg.norm(vector))


def batch(rows: Sequence[Row]) -> tuple[np.ndarray, np.ndarray]:
    return np.stack([features(text) for text, _ in rows]), np.array([label for _, label in rows])


def softmax(logits: np.ndarray) -> np.ndarray:
    values = np.exp(logits - logits.max(axis=1, keepdims=True))
    return values / values.sum(axis=1, keepdims=True)


def output_gradient(probability: np.ndarray, labels: np.ndarray) -> np.ndarray:
    gradient = probability.copy()
    gradient[np.arange(len(labels)), labels] -= 1
    return gradient / len(labels)


def scores(probability: np.ndarray, labels: np.ndarray) -> dict:
    return {
        "accuracy": float(np.mean(probability.argmax(axis=1) == labels)),
        "loss": -float(np.log(np.maximum(probability[np.arange(len(labels)), labels], 1e-12)).mean()),
        "count": len(labels),
    }


class Classifier:
    def __init__(self, projection: np.ndarray, bias: np.ndarray, head: np.ndarray, output_bias: np.ndarray):
        self.projection, self.bias, self.head, self.output_bias = projection, bias, head, output_bias

    @classmethod
    def pretrain(cls) -> "Classifier":
        """Fit the base once on the generic source corpus, before seeing a desk shard."""
        rng = np.random.default_rng(90210)
        projection = rng.normal(0, 0.06, (HIDDEN, FEATURES)).astype(np.float32)
        bias = np.zeros(HIDDEN, dtype=np.float32)
        head = rng.normal(0, 0.18, (len(LABELS), HIDDEN)).astype(np.float32)
        output_bias = np.zeros(len(LABELS), dtype=np.float32)
        x, labels = batch(source_data())
        for _ in range(130):
            hidden = np.tanh(x @ projection.T + bias)
            delta = output_gradient(softmax(hidden @ head.T + output_bias), labels)
            gradient = (delta @ head) * (1 - hidden ** 2)
            head -= 0.5 * (delta.T @ hidden)
            output_bias -= 0.5 * delta.sum(axis=0)
            projection -= 0.5 * (gradient.T @ x)
            bias -= 0.5 * gradient.sum(axis=0)
        return cls(projection, bias, head, output_bias)

    @classmethod
    def load(cls, path: Path) -> "Classifier":
        with np.load(path, allow_pickle=False) as payload:
            return cls(*(payload[name] for name in ("projection", "bias", "head", "output_bias")))

    def save(self, path: Path) -> None:
        np.savez(path, projection=self.projection, bias=self.bias, head=self.head, output_bias=self.output_bias)

    def initial_adapter(self, rank: int, seed: int) -> Adapter:
        rng = np.random.default_rng(seed)
        a = rng.normal(0, 0.08, (rank, FEATURES)).astype(np.float32)
        return {LAYER: Factors(a, np.zeros((HIDDEN, rank), dtype=np.float32))}

    def probabilities(self, x: np.ndarray, adapter: Adapter | None = None) -> np.ndarray:
        hidden = x @ self.projection.T + self.bias
        if adapter is not None:
            factors = adapter[LAYER]
            hidden += (x @ factors.a.T) @ factors.b.T
        return softmax(np.tanh(hidden) @ self.head.T + self.output_bias)

    def train(
        self, job: Job, data: tuple[np.ndarray, np.ndarray], seed: int,
        progress: Callable[[int], None] | None = None,
    ) -> TrainingResult:
        x, labels = data
        base_hidden = x @ self.projection.T + self.bias
        if job.backbone_delta is not None:
            backbone = job.backbone_delta[LAYER]
            base_hidden += (x @ backbone.a.T) @ backbone.b.T
        factors = job.initial[LAYER]
        a, b = factors.a.copy(), factors.b.copy()
        rng = np.random.default_rng([seed, job.tick])
        first_a, second_a = np.zeros_like(a), np.zeros_like(a)
        first_b, second_b = np.zeros_like(b), np.zeros_like(b)
        freeze_a = job.method == "ffa-lora"
        for step in range(1, job.profile.steps + 1):
            indices = rng.choice(len(x), size=min(32, len(x)), replace=False)
            examples = x[indices]
            low_rank = examples @ a.T
            hidden = np.tanh(base_hidden[indices] + low_rank @ b.T)
            delta = output_gradient(softmax(hidden @ self.head.T + self.output_bias), labels[indices])
            gradient = (delta @ self.head) * (1 - hidden ** 2)
            if not freeze_a:
                adam(a, (gradient @ b).T @ examples, first_a, second_a, step)
            adam(b, gradient.T @ low_rank, first_b, second_b, step)
            if progress is not None:
                progress(step)
        return TrainingResult({LAYER: Factors(a, b)}, frozen_parameter_bytes=PARAMETERS * 4)


def adam(weights, gradient, first, second, step):
    first *= 0.9
    first += 0.1 * gradient
    second *= 0.999
    second += 0.001 * gradient ** 2
    weights -= 0.012 * (first / (1 - 0.9 ** step)) / (np.sqrt(second / (1 - 0.999 ** step)) + 1e-8)


def predict(model: Classifier, text: str, adapter: Adapter | None = None) -> list[dict]:
    probabilities = model.probabilities(features(text)[None, :], adapter)[0]
    return [{"label": LABELS[index], "probability": float(probabilities[index])}
            for index in probabilities.argsort()[::-1]]
