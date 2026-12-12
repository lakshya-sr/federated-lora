"""Server-side export of a local pretrained checkpoint and committed adapters."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from safetensors.numpy import load_file, save_file

from ...adapters import Adapter
from .model import LlamaConfig, TARGETS


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _run_converter(converter, script, *args):
    try:
        subprocess.run([sys.executable, str(converter / script), *map(str, args)], check=True)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"{script} failed with exit status {error.returncode}") from error


def _fingerprint(weights_path):
    with weights_path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def open_publisher(source: Path, bundle: Path, output: Path, converter: Path):
    source, bundle, output, converter = (path.resolve() for path in (source, bundle, output, converter))
    if not bundle.exists():
        prepare(source, bundle, converter)
    fingerprint = _fingerprint(source / "model.safetensors")
    if fingerprint != json.loads((bundle / "base.json").read_text(encoding="utf-8"))["weights_sha256"]:
        raise ValueError("pretrained source weights differ from the exported bundle")
    return AdapterPublisher(source, bundle, output, converter)


def prepare(source: Path, bundle: Path, converter: Path):
    """Create an immutable training and inference bundle from local HF files."""
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=bundle.parent) as temporary:
        staging = Path(temporary) / "bundle"
        staging.mkdir()
        config = LlamaConfig.read(source / "config.json")
        weights_path = source / "model.safetensors"
        weights = load_file(weights_path)
        hf_input = source
        if config.tied:
            head = weights.pop("lm_head.weight", None)
            if "model.embed_tokens.weight" not in weights and head is not None:
                weights["model.embed_tokens.weight"] = head
                # A tied checkpoint can store the shared tensor under the LM-head name.
                # LLaMA GGUF needs it under the token embedding name.
                hf_input = Path(temporary) / "normalized-hf"
                hf_input.mkdir()
                for path in source.iterdir():
                    if path.is_file() and path.suffix in (".json", ".model"):
                        shutil.copyfile(path, hf_input / path.name)
                save_file(weights, hf_input / "model.safetensors", metadata={"format": "pt"})
        for artifact in ("config.json", "tokenizer.json"):
            shutil.copyfile(source / artifact, staging / artifact)
        np.savez(staging / "base_weights.npz", **weights)
        _run_converter(converter, "convert_hf_to_gguf.py", hf_input,
                       "--outtype", "q8_0", "--outfile", staging / "base.gguf")
        _write_json(staging / "base.json", {"weights_sha256": _fingerprint(weights_path)})
        staging.rename(bundle)


class AdapterPublisher:
    """Compile every committed version with a bounded background queue."""

    def __init__(self, source: Path, bundle: Path, output: Path, converter: Path):
        self.source, self.output, self.converter = source, output, converter
        self.base = json.loads((bundle / "base.json").read_text(encoding="utf-8"))["weights_sha256"]
        self.output.mkdir(parents=True, exist_ok=True)
        if any(self.output.iterdir()):
            raise ValueError("adapter output directory must be empty for a new run")
        self.pending = deque()

    def __enter__(self):
        self.worker = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name("_adapter_converter.py")),
             str(self.converter / "convert_lora_to_gguf.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
        )
        self.pool = ThreadPoolExecutor(max_workers=1)
        return self

    def __exit__(self, exc_type, *_):
        finished = False
        try:
            if exc_type is None:
                for future in self.pending:
                    future.result()
                finished = bool(self.pending)
        finally:
            if not finished:
                self.worker.terminate()
            try:
                self.pool.shutdown(cancel_futures=True)
            finally:
                with suppress(BrokenPipeError):
                    self.worker.stdin.close()
                self.worker.stdout.close()
                self.worker.wait()

    def submit(self, version: int, adapter: Adapter):
        if len(self.pending) == 2:
            self.pending[0].result()
            self.pending.popleft()
        previous = self.pending[-1] if self.pending else None
        self.pending.append(self.pool.submit(self._publish, version, adapter, previous))

    def _convert(self, peft_dir: Path, gguf: Path) -> None:
        args = [str(peft_dir), "--base", str(self.source), "--outtype", "f32", "--outfile", str(gguf)]
        try:
            self.worker.stdin.write(json.dumps(args) + "\n")
            self.worker.stdin.flush()
        except BrokenPipeError as error:
            raise RuntimeError("convert_lora_to_gguf.py worker exited before conversion") from error
        if self.worker.stdout.readline() != "ok\n":
            raise RuntimeError("convert_lora_to_gguf.py worker exited during conversion")
        if not gguf.is_file() or gguf.stat().st_size == 0:
            raise RuntimeError("convert_lora_to_gguf.py did not write an adapter")

    def _publish(self, version, adapter, previous):
        if previous is not None:
            previous.result()
        arrays = {f"{name}.lora_{side}.weight": np.ascontiguousarray(getattr(factors, side.lower()))
                  for name, factors in adapter.items() for side in ("A", "B")}
        ranks = {factors.rank for factors in adapter.values()}
        if len(ranks) != 1:
            raise ValueError("GGUF export requires a common rank for the committed layers")
        rank = ranks.pop()
        with TemporaryDirectory(dir=self.output) as temporary:
            root = Path(temporary)
            peft_dir = root / "adapter"
            peft_dir.mkdir()
            _write_json(peft_dir / "adapter_config.json", {
                "base_model_name_or_path": str(self.source), "peft_type": "LORA", "task_type": "CAUSAL_LM",
                "r": rank, "lora_alpha": rank, "target_modules": list(TARGETS), "bias": "none",
            })
            save_file(arrays, peft_dir / "adapter_model.safetensors")
            staging = root / "version"
            staging.mkdir()
            np.savez(staging / "global_lora.npz", **arrays)
            self._convert(peft_dir, staging / "global_lora.gguf")
            directory = f"version-{version}"
            staging.rename(self.output / directory)
            manifest = root / "latest.json"
            _write_json(manifest, {"version": version, "directory": directory, "base_sha256": self.base})
            manifest.replace(self.output / "latest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--llama-cpp", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source.resolve(), args.bundle.resolve(), args.llama_cpp.resolve())


if __name__ == "__main__":
    main()
