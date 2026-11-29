"""Run matched dropout comparisons and compact-SVD server ablations."""

import argparse
import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from .backends import get_backend
from .profiles import device_profiles
from .simulation import RunConfig, simulate


CONDITIONS = {
    "zero": "Zero dropout",
    "random": "30% random",
    "correlated": "30% capability-correlated",
    "no-cap": "Capping off",
    "no-clip": "Clipping off",
    "no-discount": "Staleness discount off",
}


def study_configs(seed: int, ticks: int, cap: int, clip: float) -> dict[str, RunConfig]:
    correlated = RunConfig(
        seed=seed, ticks=ticks, method="compact", outages="correlated",
        dropout_rate=0.3, example_cap=cap, clip_norm=clip,
    )
    return {
        "zero": replace(correlated, outages="none", dropout_rate=0.0),
        "random": replace(correlated, outages="random"),
        "correlated": correlated,
        "no-cap": replace(correlated, example_cap=0),
        "no-clip": replace(correlated, clip_norm=0.0),
        "no-discount": replace(correlated, staleness_power=0.0),
    }


def _write_run(path: Path, rows) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def run_study(
    data: Path,
    output: Path,
    seeds: list[int],
    ticks: int,
    max_length: int,
    eval_max_examples: int,
    cap: int,
    clip: float,
    *,
    conditions: tuple[str, ...] = tuple(CONDITIONS),
    measure: bool = False,
) -> None:
    directories = {seed: (data / f"dolly-seed{seed}").resolve() for seed in seeds}
    configs = {
        seed: {name: config for name, config in study_configs(seed, ticks, cap, clip).items() if name in conditions}
        for seed in seeds
    }
    settings = {
        "model": "tinystories",
        "max_length": max_length,
        "eval_max_examples": eval_max_examples,
        "evaluate_on_commit": False,
        **({"measure": True} if measure else {}),
        "seeds": seeds,
        "split_manifest_sha256": {
            str(seed): sha256((directory / "splits.json").read_bytes()).hexdigest()
            for seed, directory in directories.items()
        },
        "runs": {
            str(seed): {name: asdict(config) for name, config in group.items()}
            for seed, group in configs.items()
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    settings_path = output / "study.json"
    if settings_path.exists():
        if json.loads(settings_path.read_text(encoding="utf-8")) != settings:
            raise ValueError(f"existing study settings differ in {output}")
    else:
        settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    for seed, group in configs.items():
        pending = {
            name: config for name, config in group.items()
            if not (output / f"seed{seed}-{name}.jsonl").exists()
        }
        if not pending:
            continue
        backend = get_backend(
            "tinystories", seed, dataset_dir=str(directories[seed]),
            max_length=max_length, eval_max_examples=eval_max_examples,
        )
        profiles = device_profiles(counts=backend.counts)
        initial = backend.initial_adapter(16)
        initial_metrics = backend.evaluate(initial)

        def train_batch(jobs):
            return {job.profile.client_id: backend.train(job) for job in jobs}

        def evaluate(adapter):
            return initial_metrics if adapter is initial else backend.evaluate(adapter)

        for name, config in pending.items():
            print(f"Running seed {seed}, {name}", flush=True)
            path = output / f"seed{seed}-{name}.jsonl"
            rows = simulate(
                config, initial, train_batch, evaluate, profiles=profiles,
                evaluate_on_commit=False, record_policy=True, measure=measure,
            )
            _write_run(path, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 23, 41])
    parser.add_argument("--ticks", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--eval-max-examples", type=int, default=8, help="per split, or zero for all")
    parser.add_argument("--example-cap", type=int, default=3000)
    parser.add_argument("--clip-norm", type=float, default=0.5)
    parser.add_argument("--conditions", nargs="+", choices=tuple(CONDITIONS), default=tuple(CONDITIONS))
    parser.add_argument("--measure", action="store_true", help="record influence, timing and download bytes")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        parser.error("--seeds must contain distinct non-negative values")
    if len(set(args.conditions)) != len(args.conditions):
        parser.error("--conditions must contain distinct conditions")
    if args.example_cap < 1 or args.clip_norm <= 0:
        parser.error("the reference condition requires an enabled example cap and clipping bound")
    run_study(
        args.dataset_root, args.output, args.seeds, args.ticks, args.max_length,
        args.eval_max_examples, args.example_cap, args.clip_norm,
        conditions=tuple(args.conditions), measure=args.measure,
    )


if __name__ == "__main__":
    main()
