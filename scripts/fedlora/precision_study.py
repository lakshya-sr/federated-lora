"""Run matched FP16 and FP16/NF4 compact-SVD comparisons on Dolly."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from .backends import get_backend
from .dropout_study import _write_run
from .matched_study import CONDITIONS, METHODS, SeedStudy, load_reference
from .profiles import PRECISION_PROFILES, device_profiles, precision_metadata
from .simulation import RunConfig
from .training_cache import cached_training, training_revision


BASELINES = tuple(method for method in METHODS if method != "compact")


def trace_path(directory: Path, seed: int, condition: str, precision: str, method: str = "compact") -> Path:
    name = method
    if precision != "fp32":
        name = precision if method == "compact" else f"{method}-{precision}"
    return directory / f"seed{seed}-{name}-{condition}.jsonl"


def precision_settings(reference: Path, matched: dict, fingerprint: str, suite: str = "compact") -> dict:
    seeds = matched["seeds"]
    references = (
        [(condition, "compact", condition) for condition in CONDITIONS]
        if suite == "compact" else [(method, method, "correlated") for method in BASELINES]
    )
    return {
        "reference_sha256": fingerprint, "seeds": seeds,
        **({"suite": suite} if suite != "compact" else {}),
        "precision_by_client": {
            precision: precision_metadata(device_profiles(precision_profile=precision))["client_precision"]
            for precision in PRECISION_PROFILES
        },
        "reference_trace_sha256": {
            str(seed): {
                key: sha256(trace_path(reference, seed, condition, "fp32", method).read_bytes()).hexdigest()
                for key, method, condition in references
            }
            for seed in seeds
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("outputs/matched-fp32"))
    parser.add_argument("--dataset-root", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only-seeds", nargs="+", type=int, help="run a subset of the reference seeds")
    parser.add_argument("--suite", choices=("compact", "baselines"), default="compact")
    parser.add_argument("--only-methods", nargs="+", choices=METHODS, help="run a subset of the selected suite")
    args = parser.parse_args()
    matched, fingerprint = load_reference(args.reference, args.dataset_root)
    seeds = matched["seeds"]
    if args.only_seeds and not set(args.only_seeds).issubset(seeds):
        parser.error("--only-seeds must be drawn from the reference study")
    cases = (
        [("compact", condition, precision) for condition in CONDITIONS for precision in PRECISION_PROFILES[1:]]
        if args.suite == "compact" else [(method, "correlated", "mixed") for method in BASELINES]
    )
    if args.only_methods:
        if not set(args.only_methods).issubset({method for method, _, _ in cases}):
            parser.error("--only-methods must be drawn from the selected suite")
        cases = [case for case in cases if case[0] in args.only_methods]
    settings = precision_settings(args.reference, matched, fingerprint, args.suite)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "study.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != settings:
            raise ValueError(f"existing precision study settings differ in {args.output}")
    else:
        _write_run(manifest, [settings])

    revision = None
    for seed in args.only_seeds or seeds:
        pending = [
            (path, method, condition, precision)
            for method, condition, precision in cases
            if not (path := trace_path(args.output, seed, condition, precision, method)).exists()
        ]
        if not pending:
            continue
        if revision is None:
            revision = training_revision()
        backend = get_backend(
            matched["model"], seed, dataset_dir=str((args.dataset_root / f"dolly-seed{seed}").resolve()),
            max_length=matched["max_length"], eval_max_examples=matched["eval_examples_per_split"],
        )
        _, initial_method, initial_case, _ = pending[0]
        initial_path = trace_path(args.reference, seed, initial_case, "fp32", initial_method)
        with initial_path.open(encoding="utf-8") as handle:
            initial_holdout = json.loads(next(handle))["full_holdout"]
        study = SeedStudy(backend, seed, matched["ticks"], reference_holdout=initial_holdout)
        for path, method, condition, precision in pending:
            if path.exists():
                continue
            config = RunConfig(**matched["federated_configs"][str(seed)][f"{method}-{condition}"])
            profiles = device_profiles(
                counts=backend.counts, fixed_rank=config.fixed_rank, precision_profile=precision,
            )
            namespace = f"{fingerprint}:{revision}:{seed}:{method}:{condition}:{precision}"
            train_batch = cached_training(backend.train, args.output / ".training-cache" / path.stem, namespace)
            started = perf_counter()
            print(f"Running {path.stem}", flush=True)
            _write_run(path, study.run_federated(config, profiles, train_batch=train_batch))
            print(f"Completed {path.stem} in {perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
