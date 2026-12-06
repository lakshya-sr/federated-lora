"""Fine-tune BERT-Tiny on English MASSIVE with federated LoRA over TCP."""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import sleep
from uuid import uuid4

from ...telemetry import file_sink
from ..processes import listening_port
from .data import download, partition, read, write
from .runtime import ADAPTER, BASE, CACHE, DEFAULTS, EVENTS, MANIFEST, METHODS, RESULTS
from .runtime import build_model, evaluate_final, host, validate, work


def demo(directory: Path, cache: Path, dataset_file: Path | None, settings: dict) -> None:
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    events = directory / EVENTS
    if events.exists():
        raise ValueError("Choose a new output directory for each demo.")
    events.touch(exist_ok=False)
    emit = file_sink(str(events))
    data, calibration, shards, holdouts = partition(
        read(dataset_file or download(cache)), settings["clients"], settings["seed"],
    )
    (directory / MANIFEST).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    for device, rows in shards.items():
        shard = directory / "devices" / device
        shard.mkdir(parents=True)
        write(shard / "train.jsonl", rows)
    for split, rows in holdouts.items():
        write(directory / f"{split}.jsonl", rows)
    print(f"Fitting the frozen-encoder baseline head on {len(calibration):,} training examples", flush=True)
    model = build_model(data["labels"], settings["seed"], cache)
    model.fit_head(calibration, directory / BASE)
    emit({"event": "prepared", "parameters": model.parameters, **data})
    del model

    command = [sys.executable, "-m", __package__, "--output", str(directory), "--cache", str(cache)]
    for key, value in settings.items():
        command.extend((f"--{key}", str(value)))
    environment = os.environ | {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"}
    children = []
    try:
        server = subprocess.Popen(command + ["--role", "server"], env=environment)
        children.append(server)
        port = listening_port(events, server, timeout=180)
        for device in shards:
            children.append(subprocess.Popen(
                command + ["--role", device, "--port", str(port)], env=environment,
            ))
        while any(child.poll() is None for child in children):
            if any(child.poll() not in (None, 0) for child in children):
                break
            sleep(0.1)
        if any(child.poll() != 0 for child in children):
            raise RuntimeError("A MASSIVE training process failed. Check the run log.")
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=4)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()

    local = {device: json.loads((directory / "devices" / device / "local-scores.json").read_text())
             for device in shards}
    validation = []
    final = None
    for line in events.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event["event"] in ("initial", "commit", "tick") and "classification" in event:
            validation.append({"version": event["version"], **event["classification"]})
        if event["event"] == "final":
            final = event
    if final is None:
        raise RuntimeError("The training server stopped before completing the run.")
    test = evaluate_final(directory, cache, settings["seed"])
    emit({"event": "test-scores", **test})
    emit({"event": "local-only", "devices": local})
    results = {
        "settings": settings, "dataset": data, "validation": validation,
        **test, "local_only": local, "version": final["version"],
        "adapter_saved": (directory / ADAPTER).is_file(),
    }
    (directory / RESULTS).write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"MASSIVE results: {directory / RESULTS}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache", type=Path, default=CACHE, help="cache for the dataset and Google checkpoint")
    parser.add_argument("--dataset-file", type=Path, help="use an existing official en-US JSONL file")
    parser.add_argument("--rounds", type=int, default=DEFAULTS["rounds"])
    parser.add_argument("--clients", type=int, default=DEFAULTS["clients"])
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--method", choices=METHODS, default=DEFAULTS["method"])
    parser.add_argument("--dropout", type=float, default=DEFAULTS["dropout"])
    parser.add_argument("--role", help=argparse.SUPPRESS)
    parser.add_argument("--port", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    directory = args.output or Path("outputs/massive") / (
        datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6]
    )
    cache = args.cache.resolve()
    try:
        settings = validate(vars(args))
        if args.role == "server":
            host(directory, cache, args.rounds, args.seed, args.method)
        elif args.role is not None:
            work(directory, cache, args.port, args.role, args.rounds, args.seed, args.method, args.dropout)
        else:
            demo(directory, cache, args.dataset_file, settings)
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, ImportError, EOFError) as error:
        parser.exit(1, f"MASSIVE demo: {error}\n")


if __name__ == "__main__":
    main()
