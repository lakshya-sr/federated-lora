"""Connect the MASSIVE task to the shared TCP training endpoints."""

import json
from functools import lru_cache, partial
from pathlib import Path

from ...backends import Backend
from ...checkpoint import ModelConfig, read_checkpoint, save_checkpoint
from ...distributed.client import Worker, fit, session_id
from ...distributed.server import Network, serve
from ...live import LiveSettings
from ...profiles import Profile
from ...simulation import Job, RunConfig
from ...telemetry import file_sink
from .data import read


BASE = "intent-head.npz"
ADAPTER = "global-intent-adapter.npz"
EVENTS = "events.jsonl"
RESULTS = "results.json"
MANIFEST = "dataset.json"
CACHE = Path("outputs/massive-cache")
METHODS = ("compact", "dense", "fedit")
DEFAULTS = {"rounds": 6, "clients": 3, "seed": 17, "method": "compact", "dropout": 0.0}


def validate(request: dict) -> dict:
    if not isinstance(request, dict):
        raise ValueError("Send demo settings as a JSON object.")
    values = DEFAULTS | {key: request[key] for key in DEFAULTS if key in request}
    for key, minimum, maximum in (("rounds", 1, 20), ("clients", 3, 5), ("seed", 0, 2**32 - 1)):
        if type(values[key]) is not int or not minimum <= values[key] <= maximum:
            raise ValueError(f"Choose {key} between {minimum} and {maximum}.")
    if values["method"] not in METHODS:
        raise ValueError("Choose compact, dense, or FedIT aggregation.")
    if type(values["dropout"]) not in (int, float) or not 0 <= values["dropout"] <= 1:
        raise ValueError("Choose a dropout rate between 0 and 100%.")
    return values


def manifest(directory: Path) -> dict:
    return json.loads((directory / MANIFEST).read_text(encoding="utf-8"))


def build_model(labels: list[str], seed: int, cache: Path):
    import torch

    from .model import IntentModel

    torch.set_num_threads(1)
    return IntentModel(labels, seed, cache / "huggingface")


def _scores(logits, targets, seen) -> dict:
    from .model import scores

    return {
        "overall": scores(logits, targets),
        "seen": scores(logits[seen], targets[seen]),
        "unseen": scores(logits[~seen], targets[~seen]),
    }


def _holdout(model, path: Path, devices: list[dict]):
    import torch

    rows = read(path)
    tokens, targets = model.batch(rows)
    masks = {device["id"]: torch.isin(
        targets, torch.tensor([model.label_ids[label] for label in device["labels"]]),
    ) for device in devices}
    return tokens, targets, masks


def evaluate(model, holdout, adapter=None) -> dict:
    from .model import scores

    tokens, targets, masks = holdout
    logits = model.logits(tokens, adapter)
    return {
        "overall": scores(logits, targets),
        "devices": {device: _scores(logits, targets, seen) for device, seen in masks.items()},
    }


def host(directory: Path, cache: Path, rounds: int, seed: int, method: str) -> None:
    from .model import MAX_LENGTH, MODEL

    dataset = manifest(directory)
    model = build_model(dataset["labels"], seed, cache)
    print(f'Fitting the frozen-encoder baseline head on {dataset["calibration_examples"]:,} training examples', flush=True)
    model.fit_head(read(directory / "calibration.jsonl"), directory / BASE)
    emit = file_sink(str(directory / EVENTS))
    emit({"event": "prepared", "parameters": model.parameters, **dataset})
    devices = dataset["devices"]
    validation = _holdout(model, directory / "dev.jsonl", devices)
    config = RunConfig(
        seed=seed, ticks=rounds, method=method, outages="none", dropout_rate=0,
        global_rank=8 if method == "fedit" else 16, buffer_size=len(devices),
        example_cap=min(device["examples"] for device in devices), clip_norm=4.0,
    )

    def evaluate_round(adapter):
        return {"classification": evaluate(model, validation, adapter)}

    def save_final(version, adapter):
        if version:
            save_checkpoint(directory / ADAPTER, ModelConfig(MODEL, seed, MAX_LENGTH, method, version), adapter)

    serve(
        Network(("127.0.0.1", 0), min_clients=len(devices), max_clients=len(devices), join_timeout=180),
        config, LiveSettings(reply_timeout=120, buffer_wait=12),
        client_options={"model": MODEL, "seed": seed},
        load_backend=lambda: Backend(model.initial_adapter, model.train, evaluate_round),
        emit=emit, save_final=save_final, measure=True, requires_local_data=True,
        supported_precisions=("fp32",), evaluate_on_commit=True,
    )


def work(directory: Path, cache: Path, port: int, device_id: str, rounds: int, seed: int, method: str, dropout: float):
    from .model import MODEL

    dataset = manifest(directory)
    devices = {device["id"]: device for device in dataset["devices"]}
    device = devices[device_id]
    shard = directory / "devices" / device_id
    rows = read(shard / "train.jsonl")
    model = build_model(dataset["labels"], seed, cache)
    model.load_head(directory / BASE)
    index = int(device_id.rsplit("-", 1)[1])
    train_seed = seed + index * 1024
    train = partial(model.train, data=model.batch(rows), seed=train_seed)
    profile = Profile(
        client_id=index, rank=8 if method == "fedit" else device["rank"],
        steps=device["steps"], examples=len(rows), delay_ticks=0,
    )

    def load_backend(options):
        if options != {"model": MODEL, "seed": seed}:
            raise ValueError("The server and device model configurations differ.")
        return Backend(model.initial_adapter, train, lambda _: {})

    fit(
        Worker(("127.0.0.1", port), device_id, session_id(None), profile.rank, profile.steps,
               seed=train_seed, reply_delay=index * 0.15, dropout_rate=dropout, reconnect_timeout=180),
        load_backend, examples=profile.examples, has_local_data=True,
    )

    emit = file_sink(str(directory / EVENTS))
    adapter = model.initial_adapter(profile.rank)
    emit({"event": "control-progress", "device": device_id, "completed": 0, "jobs": rounds})
    for step in range(rounds):
        adapter = train(Job(profile, step, 0, adapter, method)).adapter
        emit({"event": "control-progress", "device": device_id, "completed": step + 1, "jobs": rounds})
    test = _holdout(model, directory / "test.jsonl", [device])
    metrics = evaluate(model, test, adapter)["devices"][device_id]
    (shard / "local-scores.json").write_text(json.dumps(metrics, allow_nan=False), encoding="utf-8")
    emit({"event": "control-scored", "device": device_id})


def evaluate_final(directory: Path, cache: Path, seed: int) -> dict:
    from .model import MODEL

    dataset = manifest(directory)
    model = build_model(dataset["labels"], seed, cache)
    model.load_head(directory / BASE)
    holdout = _holdout(model, directory / "test.jsonl", dataset["devices"])
    path = directory / ADAPTER
    return {
        "pretrained": evaluate(model, holdout),
        "federated": evaluate(model, holdout, read_checkpoint(path, supported_models=(MODEL,))[1])
        if path.is_file() else None,
    }


@lru_cache(maxsize=2)
def _inference_model(directory: Path, cache: Path):
    model = build_model(manifest(directory)["labels"], 0, cache)
    model.load_head(directory / BASE)
    return model


def compare_predictions(directory: Path, text: str, cache: Path = CACHE) -> dict:
    from .model import MODEL

    model = _inference_model(directory.resolve(), cache.resolve())
    path = directory / ADAPTER
    return {
        "base": model.predict(text),
        "shared": model.predict(text, read_checkpoint(path, supported_models=(MODEL,))[1])
        if path.is_file() else None,
    }
