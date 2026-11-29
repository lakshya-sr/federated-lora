"""Persist deterministic local training batches for interrupted precision runs."""

from collections.abc import Callable, Sequence
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .adapters import Factors
from .simulation import Job, TrainBatch, TrainingResult


def training_revision() -> str:
    digest = sha256()
    for name in ("language_model.py", "backends.py", "dolly_batches.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    packages = {name: version(name) for name in ("torch", "transformers", "tokenizers", "peft", "numpy")}
    try:
        packages["bitsandbytes"] = version("bitsandbytes")
    except PackageNotFoundError:
        packages["bitsandbytes"] = None
    digest.update(json.dumps(packages, sort_keys=True).encode())
    return digest.hexdigest()


def _batch_digest(jobs: Sequence[Job], namespace: str) -> str:
    digest = sha256(namespace.encode())
    for job in sorted(jobs, key=lambda item: item.profile.client_id):
        identity = (asdict(job.profile), job.tick, job.version, job.method)
        digest.update(json.dumps(identity, sort_keys=True).encode())
        for adapter in (job.initial, job.backbone_delta):
            if adapter is None:
                digest.update(b"null")
                continue
            digest.update(json.dumps(sorted(adapter)).encode())
            for name in sorted(adapter):
                for value in (adapter[name].a, adapter[name].b):
                    digest.update(json.dumps((value.dtype.str, value.shape)).encode())
                    digest.update(value.tobytes())
    return digest.hexdigest()


def _read_batch(path: Path) -> dict[int, TrainingResult]:
    with np.load(path, allow_pickle=False) as payload:
        metadata = json.loads(payload["metadata"].item())
        return {
            int(client): TrainingResult(
                {
                    name: Factors(payload[f"{client}-a-{index}"], payload[f"{client}-b-{index}"])
                    for index, name in enumerate(row["names"])
                },
                row["input_tokens"], row["supervised_tokens"], row["frozen_parameter_bytes"],
            )
            for client, row in metadata.items()
        }


def _write_batch(path: Path, results: dict[int, TrainingResult]) -> None:
    metadata = {}
    arrays = {}
    for client, result in results.items():
        names = sorted(result.adapter)
        metadata[str(client)] = {
            "names": names,
            "input_tokens": result.input_tokens,
            "supervised_tokens": result.supervised_tokens,
            "frozen_parameter_bytes": result.frozen_parameter_bytes,
        }
        for index, name in enumerate(names):
            arrays[f"{client}-a-{index}"] = result.adapter[name].a
            arrays[f"{client}-b-{index}"] = result.adapter[name].b
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.savez(handle, metadata=json.dumps(metadata, sort_keys=True), **arrays)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def cached_training(
    train: Callable[[Job], TrainingResult], directory: Path, namespace: str,
) -> TrainBatch:
    directory.mkdir(parents=True, exist_ok=True)

    def train_batch(jobs: Sequence[Job]) -> dict[int, TrainingResult]:
        key = _batch_digest(jobs, namespace)
        path = directory / f"tick{jobs[0].tick}-{key}.npz"
        if path.exists():
            return _read_batch(path)
        results = {job.profile.client_id: train(job) for job in jobs}
        _write_batch(path, results)
        return results

    return train_batch
