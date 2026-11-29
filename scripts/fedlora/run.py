"""Run the experiment without the Flower transport."""

import argparse
import json
from collections.abc import Sequence

from .adapters import Adapter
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
    parser.add_argument("--example-cap", type=int, default=25)
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--staleness-power", type=float, default=1.0)
    args = parser.parse_args()
    config = RunConfig(
        seed=args.seed,
        ticks=args.ticks,
        method=args.method,
        outages=args.outages,
        dropout_rate=args.dropout_rate,
        global_rank=8 if args.method == "fedit" else 16,
        example_cap=args.example_cap,
        clip_norm=args.clip_norm,
        staleness_power=args.staleness_power,
    )
    backend = get_backend(args.model, config.seed)

    def train_batch(jobs: Sequence[Job]) -> dict[int, Adapter]:
        return {job.profile.client_id: backend.train(job) for job in jobs}

    for row in simulate(config, backend.initial_adapter(config.global_rank), train_batch, backend.evaluate):
        print(json.dumps(row, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
