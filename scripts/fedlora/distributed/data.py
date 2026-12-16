"""Export separate device shards and a server holdout from the public Dolly benchmark."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..dolly import DollyData, _parse, _read, load_dolly


def read_local_examples(path: Path, *, validation: bool = False) -> DollyData:
    rows, fingerprint = _read(path)
    if not rows:
        raise ValueError(f"no usable Dolly examples in {path}")
    return DollyData(rows, tuple(range(len(rows))) if validation else (), (), fingerprint)


def read_local_examples_bytes(raw: bytes, *, validation: bool = False, source: str = "the server dataset") -> DollyData:
    rows, fingerprint = _parse(raw)
    if not rows:
        raise ValueError(f"no usable Dolly examples in {source}")
    return DollyData(rows, tuple(range(len(rows))) if validation else (), (), fingerprint)


def split_for_devices(source: Path, output: Path, clients: int, seed: int) -> tuple[int, ...]:
    data = load_dolly(source)
    indices = [index for split in data.clients for index in split.train]
    if not 1 <= clients <= len(indices) or seed < 0:
        raise ValueError("choose at least one training example per client and a nonnegative seed")
    if output.exists():
        raise FileExistsError(output)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)
    sizes = rng.multinomial(len(indices) - clients, rng.dirichlet(np.ones(clients))) + 1
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "shards"
        staging.mkdir()

        def write(name: str, chosen) -> None:
            with (staging / name).open("w", encoding="utf-8") as stream:
                for index in chosen:
                    stream.write(json.dumps(asdict(data.rows[index]), ensure_ascii=False) + "\n")

        write("validation.jsonl", data.global_validation)
        offset = 0
        for client, size in enumerate(sizes.tolist(), start=1):
            write(f"client-{client:03d}.jsonl", indices[offset:offset + size])
            offset += size
        staging.rename(output)
    return tuple(sizes.tolist())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True, help="prepared public Dolly split")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clients", type=int, required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    try:
        sizes = split_for_devices(args.dataset_dir, args.output, args.clients, args.seed)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Dataset export: {error}\n")
    print(json.dumps({"directory": str(args.output), "client_examples": sizes}))


if __name__ == "__main__":
    main()
