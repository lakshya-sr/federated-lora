"""A local linear LoRA task for testing the simulator with only NumPy."""

from collections.abc import Callable

import numpy as np

from .adapters import Adapter, Factors
from .simulation import Job


WIDTH = 24


def initial_adapter(seed: int, rank: int) -> Adapter:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((rank, WIDTH), dtype=np.float32) * 0.1
    return {"projection": Factors(a, np.zeros((WIDTH, rank), np.float32))}


def _examples(seed: int, partition: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    truth = np.random.default_rng(seed)
    weight = truth.standard_normal((WIDTH, 3)) @ truth.standard_normal((3, WIDTH)) / WIDTH
    rng = np.random.default_rng([seed, partition])
    x = rng.standard_normal((size, WIDTH), dtype=np.float32)
    return x, (x @ weight.T).astype(np.float32)


def train(job: Job, seed: int, progress: Callable[[int], None] | None = None) -> Adapter:
    a, b = job.initial["projection"].a.copy(), job.initial["projection"].b.copy()
    x, target = _examples(seed, job.profile.client_id, job.profile.examples)
    if job.backbone_delta is not None:
        frozen = job.backbone_delta["projection"]
        target = target - (x @ frozen.a.T) @ frozen.b.T
    rng = np.random.default_rng([seed, job.profile.client_id, job.tick])
    for step in range(1, job.profile.steps + 1):
        indices = rng.integers(len(x), size=8)
        batch = x[indices]
        hidden = batch @ a.T
        gradient = (hidden @ b.T - target[indices]) / len(batch)
        if job.method != "ffa-lora":
            a -= 0.05 * ((gradient @ b).T @ batch)
        b -= 0.05 * (gradient.T @ hidden)
        if progress is not None:
            progress(step)
    return {"projection": Factors(a, b)}


def evaluate(adapter: Adapter, seed: int) -> dict[str, float]:
    x, target = _examples(seed, 999, 80)
    factors = adapter["projection"]
    prediction = (x @ factors.a.T) @ factors.b.T
    return {"fixture_mse": float(np.mean((prediction - target) ** 2))}
