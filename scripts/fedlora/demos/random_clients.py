"""Launch separate TCP client processes with seeded, varied device profiles."""

import argparse
import json
import random
import subprocess
import sys
from math import isfinite
from pathlib import Path
from time import sleep

from ..profiles import CLIENT_PRECISIONS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5100)
    parser.add_argument("--count", type=int, help="number of clients (seeded choice from 3–5 if omitted)")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--prefix", default="random")
    parser.add_argument("--dropout-rate", type=float, default=0)
    parser.add_argument("--precisions", nargs="+", choices=CLIENT_PRECISIONS, default=["fp32"])
    parser.add_argument("--max-delay", type=float, default=0.5, help="maximum sampled reply delay in seconds")
    parser.add_argument("--shards", type=Path, help="directory with client-*.jsonl shards for text training")
    args = parser.parse_args()
    if not 0 <= args.dropout_rate <= 1 or not isfinite(args.max_delay) or args.max_delay < 0:
        parser.error("dropout-rate must be in [0, 1] and max-delay must be finite and nonnegative")
    rng = random.Random(args.seed)
    shards = sorted(args.shards.glob("client-*.jsonl")) if args.shards else []
    count = args.count
    if count is None:
        count = rng.randint(min(3, len(shards)), min(5, len(shards))) if shards else rng.randint(3, 5)
    if count < 1 or args.shards and count > len(shards):
        parser.error("choose a positive count and provide at least one local shard per client when using --shards")
    selected = rng.sample(shards, count) if shards else []
    children = []
    try:
        for index in range(count):
            name = f"{args.prefix}-{index + 1}"
            rank, steps, examples = rng.choice([2, 4, 8, 16]), rng.randint(1, 8), rng.randint(8, 60)
            delay = round(rng.uniform(0, args.max_delay), 3)
            precision = rng.choice(args.precisions)
            command = [
                sys.executable, "-m", "fedlora.distributed.client",
                "--host", args.host, "--port", str(args.port), "--id", name,
                "--rank", str(rank), "--steps", str(steps), "--examples", str(examples), "--precision", precision,
                "--reply-delay", str(delay), "--dropout-rate", str(args.dropout_rate),
                "--seed", str(rng.getrandbits(32)),
            ]
            profile = {
                "event": "launch", "device": name, "rank": rank, "steps": steps,
                "precision": precision, "reply_delay": delay,
            }
            if selected:
                command += ["--train-file", str(selected[index])]
                profile["shard"] = selected[index].name
            else:
                profile["examples"] = examples
            print(json.dumps(profile), flush=True)
            children.append(subprocess.Popen(command))
        while any(child.poll() is None for child in children):
            sleep(0.2)
        returncode = int(any(child.returncode != 0 for child in children))
    except KeyboardInterrupt:
        returncode = 130
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
    sys.exit(returncode)


if __name__ == "__main__":
    main()
