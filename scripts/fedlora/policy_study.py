"""Run one-at-a-time FP32 server policy ablations against the matched benchmark."""

import argparse
import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from .backends import get_backend
from .dropout_study import _write_run
from .matched_study import SeedStudy, case_profiles, study_settings
from .simulation import RunConfig


ARMS = {
    "reference": {},
    "no-cap": {"example_cap": 0},
    "no-clip": {"clip_norm": 0.0},
    "no-discount": {"staleness_power": 0.0},
}


def load_reference(reference: Path, data: Path) -> tuple[dict, str]:
    raw = (reference / "study.json").read_bytes()
    settings = json.loads(raw)
    expected = study_settings(
        data, settings["seeds"], settings["ticks"], settings["max_length"], settings["eval_examples_per_split"],
    )
    if settings != expected:
        raise ValueError("the reference study settings or split manifests differ")
    return settings, sha256(raw).hexdigest()


def ablation_configs(reference: dict, seed: int) -> dict[str, RunConfig]:
    config = RunConfig(**reference["federated_configs"][str(seed)]["compact-correlated"])
    return {name: replace(config, **changes) for name, changes in ARMS.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("outputs/matched-fp32"))
    parser.add_argument("--dataset-root", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only-seeds", nargs="+", type=int, help="run a subset of the matched seeds")
    args = parser.parse_args()
    reference, fingerprint = load_reference(args.reference, args.dataset_root)
    seeds = reference["seeds"]
    if args.only_seeds and not set(args.only_seeds).issubset(seeds):
        parser.error("--only-seeds must be drawn from the reference study")
    for seed in seeds:
        if not (args.reference / f"seed{seed}-compact-correlated.jsonl").is_file():
            parser.error(f"missing reference trace for seed {seed}")
    configs = {seed: ablation_configs(reference, seed) for seed in seeds}
    settings = {
        "reference_sha256": fingerprint, "seeds": seeds,
        "runs": {str(seed): {name: asdict(config) for name, config in cases.items()} for seed, cases in configs.items()},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "study.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != settings:
            raise ValueError(f"existing ablation settings differ in {args.output}")
    else:
        _write_run(manifest, [settings])

    for seed in args.only_seeds or seeds:
        paths = {name: args.output / f"seed{seed}-{name}.jsonl" for name in ARMS}
        if all(path.exists() for path in paths.values()):
            continue
        backend = get_backend(
            reference["model"], seed, dataset_dir=str((args.dataset_root / f"dolly-seed{seed}").resolve()),
            max_length=reference["max_length"], eval_max_examples=reference["eval_examples_per_split"],
        )
        study = SeedStudy(backend, seed, reference["ticks"])
        profiles = case_profiles(backend.counts, "compact", "native")
        for name, path in paths.items():
            if path.exists():
                continue
            started = perf_counter()
            print(f"Running {path.stem}", flush=True)
            _write_run(path, study.run_federated(configs[seed][name], profiles, measure=True))
            print(f"Completed {path.stem} in {perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
