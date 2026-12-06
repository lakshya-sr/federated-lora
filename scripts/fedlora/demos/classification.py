"""Run a synthetic incident classification benchmark across three TCP clients."""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import sleep
from uuid import uuid4

from ..classification.data import DEVICES, training_data
from ..classification.runtime import ADAPTER, EVENTS, METHODS, host, work
from ..telemetry import file_sink
from .__main__ import listening_port

DEFAULTS = {"rounds": 4, "seed": 17, "method": "compact", "dropout": 0.0}


def demo(directory: Path, rounds: int, seed: int, method: str, dropout: float) -> None:
    directory = directory.resolve()
    if (directory / EVENTS).exists():
        raise ValueError("Choose a new output directory for each demo.")
    directory.mkdir(parents=True, exist_ok=True)
    events = directory / EVENTS
    events.touch(exist_ok=False)
    emit = file_sink(str(events))
    for device in DEVICES:
        shard = directory / "devices" / device.id
        shard.mkdir(parents=True)
        (shard / "train.json").write_text(json.dumps(training_data(device, seed)), encoding="utf-8")

    cmd = [
        sys.executable, "-m", "fedlora.demos.classification", "--output", str(directory),
        "--rounds", str(rounds), "--seed", str(seed), "--method", method, "--dropout", str(dropout),
    ]
    env = os.environ | {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    children = []
    try:
        server = subprocess.Popen(cmd + ["--role", "server"], env=env)
        children.append(server)
        port = listening_port(events, server)
        for device in DEVICES:
            children.append(subprocess.Popen(
                cmd + ["--role", device.id, "--port", str(port)], env=env,
            ))
        while any(child.poll() is None for child in children):
            if any(child.poll() not in (None, 0) for child in children):
                break
            sleep(0.1)
        if any(child.poll() != 0 for child in children):
            raise RuntimeError("A classifier training process failed. Check the run log.")
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()

    local = {
        device.id: json.loads((directory / "devices" / device.id / "local-scores.json").read_text())
        for device in DEVICES
    }
    emit({"event": "local-only", "devices": local})
    summary = {"settings": {"rounds": rounds, "seed": seed, "method": method, "dropout": dropout}}
    for line in events.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event["event"] == "initial":
            summary["pretrained"] = event["classification"]
        elif event["event"] in ("tick", "final") and "classification" in event:
            summary["federated"] = event["classification"]
        if event["event"] == "final":
            summary["version"] = event["version"]
    summary["local_only"] = local
    summary["adapter_saved"] = (directory / ADAPTER).is_file()
    # The final TCP event is written before the independent client controls finish.
    with (directory / "results.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Classification results: {directory / 'results.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rounds", type=int, default=DEFAULTS["rounds"])
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--method", choices=METHODS, default=DEFAULTS["method"])
    parser.add_argument("--dropout", type=float, default=DEFAULTS["dropout"])
    parser.add_argument("--role", choices=("server", *(device.id for device in DEVICES)), help=argparse.SUPPRESS)
    parser.add_argument("--port", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.rounds <= 20 or not 0 <= args.seed < 2**32 or not 0 <= args.dropout <= 1:
        parser.error("Choose 1–20 rounds, an unsigned 32-bit seed, and dropout in [0, 1].")
    directory = args.output or Path("outputs/classification") / (
        datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6]
    )
    try:
        if args.role == "server":
            host(directory, args.seed, args.rounds, args.method)
        elif args.role:
            device = next(device for device in DEVICES if device.id == args.role)
            work(directory, args.port, device, args.seed, args.rounds, args.method, args.dropout)
        else:
            demo(directory, args.rounds, args.seed, args.method, args.dropout)
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, EOFError) as exc:
        parser.exit(1, f"Classification demo: {exc}\n")


if __name__ == "__main__":
    main()
