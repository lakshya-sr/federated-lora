"""Select the training implementation shared by both runners."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

from . import fixture
from .adapters import Adapter
from .simulation import Evaluate, Job


@dataclass(frozen=True)
class Backend:
    initial_adapter: Callable[[int], Adapter]
    train: Callable[[Job], Adapter]
    evaluate: Evaluate


def get_backend(name: str, seed: int) -> Backend:
    if name == "fixture":
        return Backend(
            partial(fixture.initial_adapter, seed),
            partial(fixture.train, seed=seed),
            partial(fixture.evaluate, seed=seed),
        )
    if name in ("gpt-neo", "tinystories"):
        from .language_model import LanguageModel

        trainer = LanguageModel(name, seed)
        return Backend(trainer.initial_adapter, trainer.train, trainer.evaluate)
    raise ValueError(f"unknown model: {name}")
