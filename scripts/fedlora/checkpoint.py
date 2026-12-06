"""Save the global adapter and the information needed to reconstruct its base."""

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .adapters import Adapter, Factors


CHECKPOINT_NAME = "global-adapter.npz"
TEXT_MODELS = {"tinystories": "TinyStories", "tinystories-2k": "TinyStories 2K"}


@dataclass(frozen=True)
class ModelConfig:
    model: str
    seed: int
    context: int
    method: str | None = None
    version: int = 0
    dolly: bool = False


def save_checkpoint(path: Path, config: ModelConfig, adapter: Adapter) -> None:
    names = sorted(adapter)
    metadata = {"schema": 1, "config": vars(config), "layers": names}
    arrays = {
        f"{side}{index}": getattr(adapter[name], side)
        for index, name in enumerate(names)
        for side in ("a", "b")
    }
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez(stream, metadata=json.dumps(metadata), **arrays)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _metadata(payload, supported_models=TEXT_MODELS) -> tuple[ModelConfig, list[str]]:
    metadata = json.loads(payload["metadata"].item())
    config = ModelConfig(**metadata["config"])
    if (
        metadata["schema"] != 1 or config.model not in supported_models
        or type(config.version) is not int or config.version < 1
        or type(config.context) is not int or not 16 <= config.context <= 2048
    ):
        raise ValueError("Unsupported text model checkpoint.")
    return config, metadata["layers"]


def read_checkpoint_config(path: Path) -> ModelConfig:
    with np.load(path, allow_pickle=False) as payload:
        return _metadata(payload)[0]


def read_checkpoint(path: Path, *, supported_models=TEXT_MODELS) -> tuple[ModelConfig, Adapter]:
    with np.load(path, allow_pickle=False) as payload:
        config, layers = _metadata(payload, supported_models)
        return config, {
            name: Factors(payload[f"a{index}"], payload[f"b{index}"])
            for index, name in enumerate(layers)
        }
