"""Run the experiment without the Flower transport."""

import argparse
import json
from collections.abc import Sequence

from .backends import get_backend
from .aggregation import FEDERATED_METHODS, FIXED_RANK_METHODS
from .local_cache import use_prepared_hf_cache
from .profiles import OUTAGE_PATTERNS, PRECISION_PROFILES, device_profiles
from .simulation import Job, RunConfig, TrainingResult, simulate


def main() -> None:
    use_prepared_hf_cache()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("fixture", "gpt-neo", "tinystories", "tinystories-2k"), default="fixture")
    parser.add_argument("--method", choices=(*FEDERATED_METHODS, "central"), default="compact")
    parser.add_argument("--outages", choices=OUTAGE_PATTERNS, default="correlated")
    parser.add_argument("--dropout-rate", type=float, default=0.3)
    parser.add_argument("--ticks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--example-cap", type=int, default=25)
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--staleness-power", type=float, default=1.0)
    parser.add_argument("--measure", action="store_true", help="record influence, timing and download bytes")
    parser.add_argument("--dataset-dir", default="", help="directory of prepared Dolly splits")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--eval-max-examples", type=int, default=64, help="per split, or zero for all")
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--precision-profile", choices=PRECISION_PROFILES, default="fp32")
    parser.add_argument("--central-rank", type=int, choices=(2, 4, 8, 16), default=8)
    parser.add_argument("--central-steps-per-tick", type=int)
    args = parser.parse_args()
    if args.ticks < 1 or args.seed < 0:
        parser.error("--ticks must be positive and --seed must be non-negative")
    if args.precision_profile != "fp32" and (args.model == "fixture" or args.method == "central"):
        parser.error("--precision-profile requires federated language-model training")
    backend = get_backend(
        args.model,
        args.seed,
        dataset_dir=args.dataset_dir,
        max_length=args.max_length,
        eval_max_examples=args.eval_max_examples,
        learning_rate=args.learning_rate,
    )
    if args.method == "central":
        if backend.fit_central is None:
            parser.error("central requires a TinyStories model and prepared Dolly splits")
        steps = args.central_steps_per_tick
        if steps is None:
            steps = sum(profile.steps for profile in device_profiles())
        if steps < 1:
            parser.error("--central-steps-per-tick must be positive")
        for row in backend.fit_central(args.central_rank, args.ticks, steps):
            print(json.dumps(row, sort_keys=True), flush=True)
        return

    config = RunConfig(
        seed=args.seed,
        ticks=args.ticks,
        method=args.method,
        outages=args.outages,
        dropout_rate=args.dropout_rate,
        global_rank=8 if args.method in FIXED_RANK_METHODS else 16,
        example_cap=args.example_cap,
        clip_norm=args.clip_norm,
        staleness_power=args.staleness_power,
    )
    profiles = device_profiles(
        fixed_rank=config.fixed_rank,
        counts=backend.counts,
        precision_profile=args.precision_profile,
    )

    def train_batch(jobs: Sequence[Job]) -> dict[int, TrainingResult]:
        return {job.profile.client_id: backend.train(job) for job in jobs}

    for row in simulate(
        config, backend.initial_adapter(config.global_rank), train_batch, backend.evaluate,
        profiles=profiles, measure=args.measure,
    ):
        print(json.dumps(row, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
