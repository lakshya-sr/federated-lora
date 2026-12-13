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


def smoke(binary: Path, model: str, *, llama_source: Path | None = None,
          llama_bundle: Path | None = None, runner: Path | None = None) -> None:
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
        rank = "8" if model == "stories-llama" else "2"
        client_args = ["--host", "127.0.0.1", "--id", "binary-smoke", "--rank", rank, "--steps", "1"]
        if model in ("tinystories", "stories-llama"):
            short = model == "stories-llama"
            row = json.dumps({
                "instruction": "Continue the story." if short else "Write a short story about a cat.",
                "context": "",
                "response": "A cat slept." if short else "The cat found a red ball and carried it home.",
                "category": "creative_writing",
            }) + "\n"
            shard = client_dir / "train.jsonl"
            shard.write_text(row, encoding="utf-8")
            validation = root / "validation.jsonl"
            validation.write_text(row, encoding="utf-8")
            context = "16" if short else "96"
            command += ["--validation-file", str(validation), "--max-length", context, "--eval-max-examples", "1"]
            client_args += ["--train-file", shard.name]
        if model == "stories-llama":
            if llama_source is None or llama_bundle is None:
                raise ValueError("stories-llama requires the source checkpoint and an exported base bundle")
            command += ["--method", "fedit", "--llama-source", str(llama_source), "--llama-bundle", str(llama_bundle),
                        "--llama-adapters", str(root / "adapters")]
            client_args += ["--llama-bundle", str(llama_bundle)]
        with logs.open("wb") as stream:
            server = subprocess.Popen(
                command, cwd=root, env=environment | {"PYTHONPATH": str(SCRIPTS)},
                stdout=stream, stderr=subprocess.STDOUT,
            )
        try:
            port = listening_port(events, server, timeout=90)
            launcher = [str(runner), str(executable)] if runner else [str(executable)]
            result = subprocess.run(
                [*launcher, *client_args, "--port", str(port), "--reconnect-timeout", "10"],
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
            if model == "stories-llama":
                published = root / "adapters"
                manifest = json.loads((published / "latest.json").read_text(encoding="utf-8"))
                version = published / manifest["directory"]
                if manifest["version"] != 1 or any(
                    (version / name).stat().st_size == 0 for name in ("global_lora.npz", "global_lora.gguf")
                ):
                    raise RuntimeError("The server did not publish both version-1 LLaMA adapters.")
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
    parser.add_argument("--model", choices=("fixture", "gpt-neo", "tinystories", "stories-llama"), default="tinystories")
    parser.add_argument("--llama-source", type=Path)
    parser.add_argument("--llama-bundle", type=Path)
    parser.add_argument("--runner", type=Path, help="optional executable that runs the copied binary")
    args = parser.parse_args()
    if args.model == "stories-llama" and (args.llama_source is None or args.llama_bundle is None):
        parser.error("--model stories-llama requires --llama-source and --llama-bundle")
    smoke(
        args.binary.resolve(strict=True), args.model,
        llama_source=args.llama_source.resolve(strict=True) if args.llama_source else None,
        llama_bundle=args.llama_bundle.resolve(strict=True) if args.llama_bundle else None,
        runner=args.runner.resolve(strict=True) if args.runner else None,
    )
