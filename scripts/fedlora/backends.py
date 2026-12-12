"""Select the training implementation shared by both runners."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import lru_cache, partial
from math import isfinite
from pathlib import Path

from . import fixture
from .adapters import Adapter
from .dolly import load_dolly
from .demos.llama import MODEL as LLAMA_MODEL
from .profiles import DEFAULT_EXAMPLE_COUNTS
from .simulation import Evaluate, Job, TrainingResult
from .telemetry import startup_stage


@dataclass(frozen=True)
class Backend:
    initial_adapter: Callable[[int], Adapter]
    train: Callable[..., TrainingResult]
    evaluate: Evaluate
    counts: tuple[int, ...] = DEFAULT_EXAMPLE_COUNTS
    fit_central: Callable[[int, int, int], Iterator[dict]] | None = None
    evaluate_full: Evaluate | None = None


@lru_cache(maxsize=4)
def get_backend(
    name: str,
    seed: int,
    *,
    dataset_dir: str = "",
    max_length: int = 128,
    eval_max_examples: int = 64,
    learning_rate: float = 0.005,
    tinystories_demo: bool = False,
    profile_role: str = "",
    llama_bundle: str = "",
) -> Backend:
    if name == LLAMA_MODEL:
        from .demos.llama.backend import LlamaTrainer

        if not dataset_dir or not llama_bundle:
            raise ValueError("stories-llama requires a prepared Dolly split and a LLaMA bundle")
        return LlamaTrainer(
            Path(llama_bundle), seed, load_dolly(Path(dataset_dir).resolve()),
            max_length, eval_max_examples, learning_rate,
        ).backend()
    if dataset_dir and name not in ("tinystories", "tinystories-2k"):
        raise ValueError("prepared Dolly splits require a TinyStories model")
    if name == "tinystories-2k" and not dataset_dir:
        raise ValueError("the compact TinyStories model requires prepared Dolly splits")
    if name == "fixture":
        return Backend(
            partial(fixture.initial_adapter, seed),
            lambda job, progress=None: TrainingResult(fixture.train(job, seed, progress)),
            partial(fixture.evaluate, seed=seed),
        )
    if name in ("gpt-neo", "tinystories", "tinystories-2k"):
        if not 16 <= max_length <= 2048 or eval_max_examples < 0:
            raise ValueError("max length must be 16–2048 and eval max examples must be non-negative")
        if not isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning rate must be positive and finite")
        data = load_dolly(Path(dataset_dir).resolve()) if dataset_dir else None
        if tinystories_demo and name == "tinystories" and data is not None:
            with startup_stage(profile_role, "model-import"):
                from .demos.tinystories import TinyStoriesDemo

            trainer = TinyStoriesDemo(
                name, seed, data, max_length, eval_max_examples, learning_rate, profile_role=profile_role,
            )
        else:
            from .language_model import LanguageModel

            trainer = LanguageModel(name, seed, data, max_length, eval_max_examples, learning_rate)
        if data is None:
            return Backend(trainer.initial_adapter, trainer.train, trainer.evaluate)
        counts = tuple(len(split.train) for split in data.clients)
        return Backend(
            trainer.initial_adapter, trainer.train, trainer.evaluate, counts, trainer.fit_central,
            partial(trainer.evaluate, full_holdout=True),
        )
    raise ValueError(f"unknown model: {name}")
