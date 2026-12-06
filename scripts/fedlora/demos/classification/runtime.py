"""Connect the incident classifier to the shared distributed endpoints."""

import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from ...adapters import Adapter
from ...aggregation import FIXED_RANK_METHODS
from ...backends import Backend
from ...checkpoint import ModelConfig, read_checkpoint, save_checkpoint
from ...distributed.client import Worker, fit, session_id
from ...distributed.server import Network, serve
from ...live import LiveSettings
from ...profiles import Profile
from ...simulation import Job, RunConfig
from ...telemetry import file_sink
from .data import DEVICES, Device, holdout
from .model import MODEL, PARAMETERS, Classifier, batch, predict, scores

BASE = "classifier-base.npz"
ADAPTER = "classifier-adapter.npz"
EVENTS = "events.jsonl"
RESULTS = "results.json"
METHODS = ("compact", "dense", "fedit")
DEFAULTS = {"rounds": 4, "seed": 17, "method": "compact", "dropout": 0.0}


def evaluation_data(device: Device):
    x, labels = batch(holdout(device))
    return x, labels, np.isin(labels, device.labels)


def device_scores(probabilities: np.ndarray, labels: np.ndarray, seen: np.ndarray) -> dict:
    return {
        "overall": scores(probabilities, labels),
        "seen": scores(probabilities[seen], labels[seen]),
        "unseen": scores(probabilities[~seen], labels[~seen]),
    }


def evaluate_model(model: Classifier, adapter: Adapter, datasets: dict) -> dict:
    devices = {}
    all_probabilities, all_labels = [], []
    for device, (x, labels, seen) in datasets.items():
        probabilities = model.probabilities(x, adapter)
        devices[device] = device_scores(probabilities, labels, seen)
        all_probabilities.append(probabilities)
        all_labels.append(labels)
    return {"classification": {
        "overall": scores(np.concatenate(all_probabilities), np.concatenate(all_labels)),
        "devices": devices,
    }}


def host(directory: Path, seed: int, rounds: int, method: str):
    emit = file_sink(str(directory / EVENTS))
    fixed = method in FIXED_RANK_METHODS
    model = Classifier.pretrain()
    model.save(directory / BASE)
    devices = [replace(device, rank=8) if fixed else device for device in DEVICES]
    emit({"event": "prepared", "parameters": PARAMETERS, "devices": [device.describe() for device in devices]})
    datasets = {device.id: evaluation_data(device) for device in DEVICES}
    config = RunConfig(
        seed=seed, ticks=rounds, method=method, outages="none", dropout_rate=0,
        global_rank=8 if fixed else 16, buffer_size=len(DEVICES),
        example_cap=96, clip_norm=1.5,
    )

    def load_backend() -> Backend:
        return Backend(
            partial(model.initial_adapter, seed=seed), model.train,
            partial(evaluate_model, model, datasets=datasets),
        )

    def save_final(version: int, adapter: Adapter) -> None:
        if version:
            save_checkpoint(directory / ADAPTER, ModelConfig(MODEL, seed, 128, method, version), adapter)

    serve(
        Network(("127.0.0.1", 0), min_clients=len(DEVICES), max_clients=len(DEVICES), shutdown_grace=0.5),
        config, LiveSettings(reply_timeout=20, buffer_wait=1.25),
        client_options={"model": MODEL, "seed": seed}, load_backend=load_backend,
        emit=emit, save_final=save_final, measure=True, requires_local_data=True,
        supported_precisions=("fp32",), evaluate_on_commit=True,
    )


def work(directory: Path, port: int, device: Device, seed: int, rounds: int, method: str, dropout: float):
    model = Classifier.load(directory / BASE)
    shard = directory / "devices" / device.id
    rows = json.loads((shard / "train.json").read_text())
    worker_seed = seed + 1 + DEVICES.index(device)
    train = partial(model.train, data=batch(rows), seed=worker_seed)
    initial = partial(model.initial_adapter, seed=seed)
    profile = Profile(
        client_id=DEVICES.index(device), rank=8 if method in FIXED_RANK_METHODS else device.rank,
        steps=device.steps, examples=len(rows), delay_ticks=0,
    )

    def load_backend(options: dict) -> Backend:
        if options != {"model": MODEL, "seed": seed}:
            raise ValueError("The server and device classifier configurations differ.")
        return Backend(initial, train, lambda _: {})

    fit(
        Worker(("127.0.0.1", port), device.id, session_id(None), profile.rank, profile.steps,
               seed=worker_seed, reply_delay=device.delay, dropout_rate=dropout),
        load_backend, examples=profile.examples, has_local_data=True,
    )

    # An isolated control uses the same shard, rank, steps, and number of local
    # jobs. Its adapter stays on the device, and only holdout scores are written.
    adapter = initial(profile.rank)
    for step in range(rounds):
        adapter = train(Job(profile, step, 0, adapter, method)).adapter
    x, labels, seen = evaluation_data(device)
    local_scores = device_scores(model.probabilities(x, adapter), labels, seen)
    (shard / "local-scores.json").write_text(json.dumps(local_scores), encoding="utf-8")


def compare_predictions(directory: Path, text: str) -> dict:
    model = Classifier.load(directory / BASE)
    path = directory / ADAPTER
    return {
        "base": predict(model, text),
        "shared": predict(model, text, read_checkpoint(path, supported_models=(MODEL,))[1])
        if path.is_file() else None,
    }
