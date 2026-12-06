"""Launch a local TCP training demo using the standalone server and clients."""

import argparse
import json
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

from ..aggregation import FEDERATED_METHODS
from ..distributed.data import split_for_devices


def listening_port(events: Path, server: subprocess.Popen, timeout: float = 30) -> int:
    deadline = monotonic() + timeout
    offset = 0
    while monotonic() < deadline:
        if events.exists():
            with events.open(encoding="utf-8") as stream:
                stream.seek(offset)
                while (line := stream.readline()).endswith("\n"):
                    offset = stream.tell()
                    event = json.loads(line)
                    if event.get("event") == "listening":
                        return event["port"]
        if server.poll() is not None:
            raise RuntimeError(f"training server exited with status {server.returncode} before it opened a port")
        sleep(0.05)
    raise RuntimeError("training server did not open a port before the startup deadline")


def demo(args: argparse.Namespace) -> None:
    output = args.output
    if output is None:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6]
        output = Path("outputs/dashboard") / run_id
    output.mkdir(parents=True)
    output = output.resolve()
    events = output / "events.jsonl"
    server_args = [
        sys.executable, "-m", "fedlora.distributed.server", "--port", "0",
        "--min-clients", str(args.clients), "--max-clients", str(args.clients),
        "--ticks", str(args.ticks), "--seed", str(args.seed), "--method", args.method,
        "--events", str(events), "--measure",
    ]
    clients_args = [
        sys.executable, "-m", "fedlora.demos.random_clients", "--count", str(args.clients),
        "--seed", str(args.seed), "--dropout-rate", str(args.dropout_rate),
    ]
    if args.dataset_dir is not None:
        shards = output / "shards"
        split_for_devices(args.dataset_dir, shards, args.clients, args.seed)
        server_args += [
            "--model", "tinystories", "--validation-file", str(shards / "validation.jsonl"),
            "--checkpoint", str(output / "global-adapter.npz"), "--example-cap", "3000",
            "--clip-norm", "0.5", "--max-length", str(args.max_length),
            "--eval-max-examples", str(args.eval_max_examples),
        ]
        clients_args += ["--shards", str(shards)]

    children = []
    try:
        server = subprocess.Popen(server_args, start_new_session=True)
        children.append(server)
        clients = subprocess.Popen(
            clients_args + ["--port", str(listening_port(events, server))], start_new_session=True,
        )
        children.append(clients)
        while clients.poll() is None:
            if server.poll() not in (None, 0):
                raise RuntimeError(f"training server exited with status {server.returncode}")
            sleep(0.1)
        if clients.returncode:
            raise RuntimeError(f"client launcher exited with status {clients.returncode}")
        if server.wait(timeout=15):
            raise RuntimeError(f"training server exited with status {server.returncode}")
    finally:
        for child in reversed(children):
            if child.poll() is None:
                # The client launcher handles SIGINT by stopping its worker processes.
                if child is server:
                    child.terminate()
                else:
                    child.send_signal(signal.SIGINT)
                try:
                    child.wait(timeout=7)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()

    print(f"Run events: {events}", flush=True)
    if (output / "global-adapter.npz").is_file():
        print(f"Checkpoint: {output / 'global-adapter.npz'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path, nargs="?", help="prepared Dolly benchmark for TinyStories")
    parser.add_argument("--output", type=Path, help="create the demo run in this directory")
    parser.add_argument("--clients", type=int, default=5)
    parser.add_argument("--ticks", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--method", choices=FEDERATED_METHODS, default="compact")
    parser.add_argument("--dropout-rate", type=float, default=0.3)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--eval-max-examples", type=int, default=24)
    args = parser.parse_args()
    if args.clients < 1 or args.ticks < 1 or args.seed < 0 or not 0 <= args.dropout_rate <= 1:
        parser.error("choose positive client and tick counts, a nonnegative seed, and a dropout rate in [0, 1]")
    try:
        demo(args)
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"Demo: {error}\n")


if __name__ == "__main__":
    main()
