"""Read the official English split and partition training by domain."""

import json
import tarfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from shutil import copyfileobj

import numpy as np


SOURCE = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
MEMBER = "1.1/data/en-US.jsonl"
RANKS = (8, 4, 2, 8, 4)
STEPS = (32, 26, 20, 24, 18)


@dataclass(frozen=True)
class Device:
    id: str
    domains: tuple[str, ...]
    labels: tuple[str, ...]
    examples: int
    rank: int
    steps: int

    def describe(self) -> dict:
        return {
            "id": self.id, "name": f"Device {self.id.rsplit('-', 1)[1]}",
            "labels": self.labels, "domains": self.domains,
            "examples": self.examples, "rank": self.rank, "steps": self.steps,
        }


def download(cache: Path) -> Path:
    path = cache / "massive-1.1-en-US.jsonl"
    if path.is_file():
        return path
    cache.mkdir(parents=True, exist_ok=True)
    print("Downloading the official MASSIVE 1.1 archive (40 MB)", flush=True)
    with NamedTemporaryFile(dir=cache, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with urlopen(SOURCE, timeout=45) as response, tarfile.open(fileobj=response, mode="r|gz") as archive:
                for member in archive:
                    if member.name.removeprefix("./") == MEMBER and member.isfile():
                        with archive.extractfile(member) as english:
                            copyfileobj(english, stream)
                        stream.close()
                        temporary.replace(path)
                        return path
            raise ValueError("The official archive did not contain the English MASSIVE split.")
        finally:
            temporary.unlink(missing_ok=True)


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def partition(
    rows: list[dict], clients: int, seed: int, calibration_ratio: float = 0.2,
) -> tuple[dict, list[dict], dict[str, list[dict]], dict[str, list[dict]]]:
    rng = np.random.default_rng(seed)
    intents, domains = defaultdict(list), defaultdict(list)
    holdouts = {"dev": [], "test": []}
    for example in rows:
        split = example["partition"]
        if split not in ("train", "dev", "test"):
            continue
        row = {"text": example["utt"], "intent": example["intent"], "domain": example["scenario"]}
        if split == "train":
            intents[row["intent"]].append(row)
        else:
            holdouts[split].append(row)
    if not intents or any(not examples for examples in holdouts.values()):
        raise ValueError("Expected the MASSIVE training, dev and test splits.")

    calibration = []
    for label, examples in sorted(intents.items()):
        if len(examples) < 2:
            raise ValueError(f"Need at least two training examples for {label}.")
        count = min(len(examples) - 1, max(1, round(len(examples) * calibration_ratio)))
        for index, position in enumerate(rng.permutation(len(examples))):
            row = examples[position]
            if index < count:
                calibration.append(row)
            else:
                domains[row["domain"]].append(row)
    if len(domains) < clients:
        raise ValueError("There are fewer training domains than devices.")

    # Keep each domain on one device and balance the shard sizes greedily.
    parts = [[] for _ in range(clients)]
    for domain in sorted(domains, key=lambda key: (-len(domains[key]), key)):
        min(parts, key=len).extend(domains[domain])
    devices, shards = [], {}
    for index, part in enumerate(parts):
        device = Device(
            f"device-{index + 1}", tuple(sorted({row["domain"] for row in part})),
            tuple(sorted({row["intent"] for row in part})), len(part), RANKS[index], STEPS[index],
        )
        devices.append(device.describe())
        shards[device.id] = part
    manifest = {"labels": sorted(intents), "devices": devices, "calibration_examples": len(calibration)}
    return manifest, calibration, shards, holdouts
