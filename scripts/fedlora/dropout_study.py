"""Run matched dropout comparisons and compact-SVD server ablations."""

import argparse
import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from .backends import get_backend
from .profiles import PRECISION_PROFILES, device_profiles
from .simulation import RunConfig, simulate


CONDITIONS = {
    "zero": "Zero dropout",
    "random": "30% random",
    "correlated": "30% capability-correlated",
    "no-cap": "Capping off",
    "no-clip": "Clipping off",
    "no-discount": "Staleness discount off",
}
SWEEP_RATES = (10, 30, 50)
SWEEP_PATTERNS = ("random", "bursty", "correlated")


def sweep_condition(pattern: str, rate: int) -> str:
    return pattern if rate == 30 else f"{pattern}-{rate}"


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


def sweep_configs(seed: int, ticks: int, cap: int, clip: float) -> dict[str, RunConfig]:
    zero = study_configs(seed, ticks, cap, clip)["zero"]
    return {
        "zero": zero,
        **{
            sweep_condition(pattern, rate): replace(zero, outages=pattern, dropout_rate=rate / 100)
            for rate in SWEEP_RATES
            for pattern in SWEEP_PATTERNS
        },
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


def _reuse_run(source: Path, path: Path, settings: dict, previous: dict, seed: int, name: str) -> bool:
    shared_fields = ("model", "max_length", "eval_max_examples", "evaluate_on_commit", "measure", "precision_profile")
    if any(settings.get(key) != previous.get(key) for key in shared_fields):
        return False
    seed_key = str(seed)
    config = settings["runs"][seed_key][name]
    if previous["runs"].get(seed_key, {}).get(name) != config:
        return False
    if settings["split_manifest_sha256"][seed_key] != previous["split_manifest_sha256"].get(seed_key):
        return False
    if config["outages"] == "bursty" and settings.get("burst_schedule") != previous.get("burst_schedule"):
        return False
    if not source.is_file():
        return False

    from .dropout_report import _read_run

    _read_run(source, config, precision_profile=settings.get("precision_profile", "fp32"))
    _write_run(path, (json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()))
    return True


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
    conditions: tuple[str, ...] | None = None,
    measure: bool = False,
    sweep: bool = False,
    reuse: tuple[Path, ...] = (),
    precision_profile: str = "fp32",
) -> None:
    directories = {seed: (data / f"dolly-seed{seed}").resolve() for seed in seeds}
    build_configs = sweep_configs if sweep else study_configs
    configs = {
        seed: {
            name: config for name, config in build_configs(seed, ticks, cap, clip).items()
            if conditions is None or name in conditions
        }
        for seed in seeds
    }
    settings = {
        "model": "tinystories",
        "max_length": max_length,
        "eval_max_examples": eval_max_examples,
        "evaluate_on_commit": False,
        **({"measure": True} if measure else {}),
        **({"precision_profile": precision_profile} if precision_profile != "fp32" else {}),
        **({"burst_schedule": "contiguous-up-to-three"} if sweep else {}),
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

    sources = [
        (directory, json.loads((directory / "study.json").read_text(encoding="utf-8")))
        for directory in reuse
    ]
    for seed, group in configs.items():
        pending = {
            name: config for name, config in group.items()
            if not (output / f"seed{seed}-{name}.jsonl").exists()
        }
        for name in list(pending):
            filename = f"seed{seed}-{name}.jsonl"
            for directory, previous in sources:
                if _reuse_run(directory / filename, output / filename, settings, previous, seed, name):
                    del pending[name]
                    print(f"Reused seed {seed}, {name} from {directory}", flush=True)
                    break
        if not pending:
            continue
        backend = get_backend(
            "tinystories", seed, dataset_dir=str(directories[seed]),
            max_length=max_length, eval_max_examples=eval_max_examples,
        )
        profiles = device_profiles(counts=backend.counts, precision_profile=precision_profile)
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
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--conditions", nargs="+", choices=tuple(CONDITIONS))
    modes.add_argument("--sweep", action="store_true", help="compare all three outage patterns and rates")
    parser.add_argument("--reuse", type=Path, action="append", default=[], help="reuse matching runs from this study")
    parser.add_argument("--measure", action="store_true", help="record influence, timing and download bytes")
    parser.add_argument("--precision-profile", choices=PRECISION_PROFILES, default="fp32")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        parser.error("--seeds must contain distinct non-negative values")
    if args.conditions and len(set(args.conditions)) != len(args.conditions):
        parser.error("--conditions must contain distinct conditions")
    if args.example_cap < 1 or args.clip_norm <= 0:
        parser.error("the reference condition requires an enabled example cap and clipping bound")
    run_study(
        args.dataset_root, args.output, args.seeds, args.ticks, args.max_length,
        args.eval_max_examples, args.example_cap, args.clip_norm,
        conditions=tuple(args.conditions) if args.conditions else None, measure=args.measure,
        sweep=args.sweep, reuse=tuple(args.reuse), precision_profile=args.precision_profile,
    )


if __name__ == "__main__":
    main()
