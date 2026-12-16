"""Prepare reproducible five-client partitions of Dolly-15k."""

import argparse
import json
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np


DATASET_REVISION = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
DATASET_SHA256 = "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec"
DATASET_URL = (
    "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/"
    f"{DATASET_REVISION}/databricks-dolly-15k.jsonl"
)
CLIENT_SHARES = (50, 25, 15, 7, 3)


@dataclass(frozen=True)
class Example:
    instruction: str
    context: str
    response: str
    category: str


@dataclass(frozen=True)
class ClientSplit:
    train: tuple[int, ...]
    validation: tuple[int, ...]


@dataclass(frozen=True)
class DollyData:
    rows: tuple[Example, ...]
    global_validation: tuple[int, ...]
    clients: tuple[ClientSplit, ...]
    fingerprint: str


def _parse(raw: bytes) -> tuple[tuple[Example, ...], str]:
    rows = []
    prompts = set()
    for number, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            row = Example(*(obj[key].strip() for key in ("instruction", "context", "response", "category")))
        except (KeyError, TypeError, AttributeError, ValueError) as error:
            raise ValueError(f"invalid Dolly record on line {number}") from error
        if not row.instruction or not row.response or not row.category:
            raise ValueError(f"missing instruction, response or category on line {number}")
        prompt = (" ".join(row.instruction.split()), " ".join(row.context.split()))
        if prompt in prompts:
            continue
        prompts.add(prompt)
        rows.append(row)
    return tuple(rows), sha256(raw).hexdigest()


def _read(path: Path) -> tuple[tuple[Example, ...], str]:
    return _parse(path.read_bytes())


def _count_for_holdout(size: int, fraction: float) -> int:
    return max(1, min(size - 1, round(size * fraction))) if size >= 2 else 0


def _partition(
    rows: tuple[Example, ...],
    *,
    seed: int,
    alpha: float,
    global_fraction: float,
    client_fraction: float,
) -> tuple[list[int], list[dict[str, list[int]]]]:
    if seed < 0 or not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("seed must be non-negative and alpha must be positive and finite")
    if not 0 < global_fraction < 1 or not 0 < client_fraction < 1:
        raise ValueError("validation fractions must be between zero and one")
    rng = np.random.default_rng(seed)
    categories = defaultdict(list)
    for index, row in enumerate(rows):
        categories[row.category].append(index)

    held_out = []
    pool = []
    for category in sorted(categories):
        indices = rng.permutation(categories[category]).tolist()
        count = _count_for_holdout(len(indices), global_fraction)
        held_out.extend(indices[:count])
        pool.extend(indices[count:])

    # Largest remainder rounding fixes each client's total quota.
    quotas, remainders = np.divmod(len(pool) * np.array(CLIENT_SHARES), 100)
    for client in np.argsort(-remainders, kind="stable")[:len(pool) - int(quotas.sum())]:
        quotas[client] += 1
    if not held_out or min(quotas) < 2:
        raise ValueError("dataset is too small for five nonempty train and validation splits")

    affinities = {
        category: rng.dirichlet(np.full(len(CLIENT_SHARES), alpha))
        for category in sorted(categories)
    }
    partitions = [[] for _ in CLIENT_SHARES]
    for index in rng.permutation(pool).tolist():
        weights = affinities[rows[index].category] * quotas
        if weights.sum() == 0:
            weights = quotas
        client = int(rng.choice(len(CLIENT_SHARES), p=weights / weights.sum()))
        partitions[client].append(index)
        quotas[client] -= 1

    clients = []
    for partition in partitions:
        count = _count_for_holdout(len(partition), client_fraction)
        clients.append({"validation": partition[:count], "train": partition[count:]})
    rng.shuffle(held_out)
    return held_out, clients


def prepare_dolly(
    output: Path,
    *,
    source: Path | None,
    seed: int,
    alpha: float,
    global_fraction: float,
    client_fraction: float,
) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    raw_path = output / "dataset.jsonl"
    if source is not None and source.resolve() != raw_path.resolve():
        shutil.copyfile(source, raw_path)
    if not raw_path.exists():
        if source is not None:
            raise FileNotFoundError(source)
        with NamedTemporaryFile(dir=output, delete=False) as temporary:
            downloaded = Path(temporary.name)
            try:
                with urlopen(DATASET_URL, timeout=90) as response:
                    shutil.copyfileobj(response, temporary)
                temporary.close()
                if sha256(downloaded.read_bytes()).hexdigest() != DATASET_SHA256:
                    raise ValueError("the downloaded Dolly file does not match the pinned checksum")
                downloaded.replace(raw_path)
            finally:
                downloaded.unlink(missing_ok=True)

    rows, fingerprint = _read(raw_path)
    held_out, clients = _partition(
        rows, seed=seed, alpha=alpha, global_fraction=global_fraction, client_fraction=client_fraction
    )
    manifest = {
        "schema": 1,
        "source_sha256": fingerprint,
        "split_seed": seed,
        "dirichlet_alpha": alpha,
        "global_validation_fraction": global_fraction,
        "client_validation_fraction": client_fraction,
        "global_validation": held_out,
        "clients": clients,
    }
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output, delete=False) as temporary:
        json.dump(manifest, temporary, sort_keys=True)
        manifest_path = Path(temporary.name)
    manifest_path.replace(output / "splits.json")
    return {
        "retained_examples": len(rows),
        "dataset_sha256": fingerprint,
        "global_validation": len(held_out),
        "clients": [
            {
                "train": len(split["train"]),
                "validation": len(split["validation"]),
                "train_categories": dict(Counter(rows[index].category for index in split["train"])),
            }
            for split in clients
        ],
    }


def load_dolly(directory: Path) -> DollyData:
    rows, fingerprint = _read(directory / "dataset.jsonl")
    manifest = json.loads((directory / "splits.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != 1 or manifest.get("source_sha256") != fingerprint:
        raise ValueError("Dolly split manifest does not match the JSONL file")
    clients = tuple(
        ClientSplit(tuple(split["train"]), tuple(split["validation"]))
        for split in manifest["clients"]
    )
    held_out = tuple(manifest["global_validation"])
    if len(clients) != len(CLIENT_SHARES) or not held_out or any(
        not split.train or not split.validation for split in clients
    ):
        raise ValueError("Dolly manifest must contain all five nonempty client splits and a holdout")
    assigned = list(held_out)
    for split in clients:
        assigned.extend(split.train)
        assigned.extend(split.validation)
    if sorted(assigned) != list(range(len(rows))):
        raise ValueError("Dolly manifest indices must cover the dataset exactly once")
    return DollyData(rows, held_out, clients, fingerprint)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="use a local Dolly JSONL file")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--global-fraction", type=float, default=0.1)
    parser.add_argument("--client-fraction", type=float, default=0.1)
    args = parser.parse_args()
    summary = prepare_dolly(
        args.output,
        source=args.source,
        seed=args.seed,
        alpha=args.alpha,
        global_fraction=args.global_fraction,
        client_fraction=args.client_fraction,
    )
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
