"""Run a copied client binary against the TCP server outside the checkout."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from fedlora.demos.processes import listening_port


def smoke(binary: Path, model: str) -> None:
    with tempfile.TemporaryDirectory(prefix="fedlora client ") as directory:
        root = Path(directory)
        client_dir = root / "client"
        client_dir.mkdir()
        executable = Path(shutil.copy2(binary, client_dir))
        events = root / "events.jsonl"
        logs = root / "server.log"
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        environment.pop("PYTHONHOME", None)
        if environment.get("HF_HOME"):
            environment["HF_HOME"] = str(Path(environment["HF_HOME"]).resolve())
        environment.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        command = [
            sys.executable, "-m", "fedlora.distributed.server", "--model", model,
            "--port", "0", "--min-clients", "1", "--max-clients", "1",
            "--ticks", "1", "--events", str(events), "--join-timeout", "180", "--reply-timeout", "180",
            "--shutdown-grace", "3",
        ]
        client_args = ["--host", "127.0.0.1", "--id", "binary-smoke", "--rank", "2", "--steps", "1"]
        if model == "tinystories":
            row = json.dumps({
                "instruction": "Write a short story about a cat.",
                "context": "",
                "response": "The cat found a red ball and carried it home.",
                "category": "creative_writing",
            }) + "\n"
            shard = client_dir / "train.jsonl"
            shard.write_text(row, encoding="utf-8")
            validation = root / "validation.jsonl"
            validation.write_text(row, encoding="utf-8")
            command += ["--validation-file", str(validation), "--max-length", "96", "--eval-max-examples", "1"]
            client_args += ["--train-file", shard.name]
        with logs.open("wb") as stream:
            server = subprocess.Popen(
                command, cwd=root, env=environment | {"PYTHONPATH": str(SCRIPTS)},
                stdout=stream, stderr=subprocess.STDOUT,
            )
        try:
            port = listening_port(events, server, timeout=90)
            result = subprocess.run(
                [str(executable), *client_args, "--port", str(port), "--reconnect-timeout", "10"],
                cwd=client_dir, env=environment, capture_output=True, text=True, timeout=260,
            )
            if result.returncode:
                raise RuntimeError(f"client exited with code {result.returncode}\n{result.stdout}{result.stderr}")
            if server.wait(timeout=30):
                raise RuntimeError(f"server exited with code {server.returncode}")
            records = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
            if not any(row["event"] == "client-upload" and row["device"] == "binary-smoke" for row in records):
                raise RuntimeError(f"No upload from the packaged client.\n{result.stdout}{result.stderr}")
            if records[-1]["event"] != "final" or records[-1]["version"] != 1:
                raise RuntimeError("The server did not commit the packaged client's update.")
            if model != "fixture" and not any(row.get("supervised_tokens", 0) for row in records):
                raise RuntimeError("The packaged client did not train on any supervised tokens.")
        except (OSError, RuntimeError, subprocess.TimeoutExpired):
            print(logs.read_text(encoding="utf-8", errors="replace"), file=sys.stderr)
            raise
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
        print(f"Packaged client completed a {model} training job and the server committed its update.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--model", choices=("fixture", "gpt-neo", "tinystories"), default="tinystories")
    args = parser.parse_args()
    smoke(args.binary.resolve(strict=True), args.model)
