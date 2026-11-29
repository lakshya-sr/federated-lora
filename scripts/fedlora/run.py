"""Run the experiment without the Flower transport."""

import argparse
import json
from collections.abc import Sequence

from .backends import get_backend
from .profiles import OUTAGE_PATTERNS
from .simulation import Job, RunConfig, simulate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("fixture", "gpt-neo", "tinystories"), default="fixture")
    parser.add_argument("--method", choices=("fedit", "dense", "compact"), default="compact")
    parser.add_argument("--outages", choices=OUTAGE_PATTERNS, default="correlated")
    parser.add_argument("--dropout-rate", type=float, default=0.3)
    parser.add_argument("--ticks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    config = RunConfig(
        seed=args.seed,
        ticks=args.ticks,
        method=args.method,
        outages=args.outages,
        dropout_rate=args.dropout_rate,
        global_rank=8 if args.method == "fedit" else 16,
    )
    backend = get_backend(args.model, config.seed)

    def train_batch(jobs: Sequence[Job]) -> dict:
        return {job.profile.client_id: backend.train(job) for job in jobs}

    for row in simulate(config, backend.initial_adapter(config.global_rank), train_batch, backend.evaluate):
        print(json.dumps(row, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
