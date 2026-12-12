"""Run the matched FP32 baseline and rank-spread studies on Dolly."""

import argparse
import json
from dataclasses import asdict, replace
from functools import cached_property
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from .backends import Backend, get_backend
from .aggregation import FIXED_RANK_METHODS
from .dropout_study import _write_run
from .profiles import Profile, device_profiles
from .simulation import RunConfig, TrainBatch, simulate


MODEL = "tinystories-2k"
METHODS = ("fedit", "ffa-lora", "flora", "flexlora", "compact")
CONDITIONS = ("none", "correlated")
RANK_LAYOUTS = {"flat": (8, 8, 8, 8, 8), "wide": (2, 16, 16, 2, 4)}
CASES = {
    "central": ("central", "none", "native"),
    **{
        f"{method}-{condition}": (method, condition, "native")
        for condition in CONDITIONS
        for method in METHODS
    },
    **{
        f"{method}-{layout}": (method, "none", layout)
        for layout in RANK_LAYOUTS
        for method in ("fedit-padded", "compact")
    },
}


def case_config(seed: int, ticks: int, method: str, condition: str) -> RunConfig:
    return RunConfig(
        seed=seed, ticks=ticks, method=method, outages=condition,
        dropout_rate=0.30 if condition == "correlated" else 0.0,
        global_rank=8 if method in FIXED_RANK_METHODS else 16,
        example_cap=3000, clip_norm=0.5,
    )


def case_profiles(counts: tuple[int, ...], method: str, layout: str):
    profiles = device_profiles(counts=counts, fixed_rank=8 if method in FIXED_RANK_METHODS else None)
    if layout == "native":
        return profiles
    return tuple(
        replace(profile, rank=rank) for profile, rank in zip(profiles, RANK_LAYOUTS[layout], strict=True)
    )


class SeedStudy:
    def __init__(
        self, backend: Backend, seed: int, ticks: int, *,
        reference_holdout: dict[str, float | int] | None = None,
    ) -> None:
        if backend.evaluate_full is None or backend.fit_central is None:
            raise ValueError("the matched study requires Dolly training and evaluation")
        self.backend = backend
        self.seed = seed
        self.ticks = ticks
        self.reference_holdout = reference_holdout
        self.templates = {rank: backend.initial_adapter(rank) for rank in (8, 16)}

    @cached_property
    def initial_holdout(self):
        if self.reference_holdout is not None:
            return self.reference_holdout
        return self.backend.evaluate_full(self.templates[16])

    def run(self, method: str, condition: str, layout: str):
        profiles = case_profiles(self.backend.counts, method, layout)
        if method != "central":
            yield from self.run_federated(case_config(self.seed, self.ticks, method, condition), profiles)
            return
        rows = self.backend.fit_central(8, self.ticks, sum(p.steps for p in profiles), full_holdout=True)
        for row in rows:
            if row["tick"] == -1:
                row.update(full_holdout=self.initial_holdout, client_ranks=[])
            yield row

    def run_federated(
        self, config: RunConfig, profiles: tuple[Profile, ...], *,
        measure: bool = False, train_batch: TrainBatch | None = None, outage_seed: int | None = None,
    ):
        last_adapter = None
        last_result = None

        def evaluate(adapter):
            nonlocal last_adapter, last_result
            if adapter is not last_adapter:
                last_adapter, last_result = adapter, self.backend.evaluate(adapter)
            return last_result

        if train_batch is None:
            train_batch = lambda jobs: {job.profile.client_id: self.backend.train(job) for job in jobs}
        rows = simulate(
            config, self.templates[config.global_rank], train_batch,
            evaluate, profiles=profiles, checkpoint_each_tick=True,
            evaluate_full=self.backend.evaluate_full, time_aggregation=not measure,
            measure=measure, record_policy=measure, outage_seed=outage_seed,
        )
        for row in rows:
            if row["tick"] == -1:
                row.update(
                    full_holdout=self.initial_holdout,
                    client_ranks=[p.rank for p in profiles],
                )
            yield row


def study_settings(data: Path, seeds: list[int], ticks: int, max_length: int, eval_examples: int) -> dict:
    return {
        "model": MODEL, "backbone_blocks": [0, 7], "seeds": seeds, "ticks": ticks, "max_length": max_length,
        "eval_examples_per_split": eval_examples, "precision": "fp32", "central_rank": 8,
        "optimizer_steps_per_tick": sum(p.steps for p in device_profiles()),
        "split_manifest_sha256": {
            str(seed): sha256((data / f"dolly-seed{seed}" / "splits.json").read_bytes()).hexdigest()
            for seed in seeds
        },
        "cases": {name: list(case) for name, case in CASES.items()},
        "federated_configs": {
            str(seed): {
                name: asdict(case_config(seed, ticks, method, condition))
                for name, (method, condition, _) in CASES.items() if method != "central"
            }
            for seed in seeds
        },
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 23, 41])
    parser.add_argument("--only-seeds", type=int, nargs="+", help="process this subset of the recorded seed list")
    parser.add_argument("--only-cases", nargs="+", choices=tuple(CASES), default=tuple(CASES))
    parser.add_argument("--ticks", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=48)
    parser.add_argument("--eval-examples", type=int, default=24)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("--seeds must contain distinct non-negative values")
    if args.only_seeds and not set(args.only_seeds).issubset(args.seeds):
        parser.error("--only-seeds must be drawn from --seeds")
    if args.ticks < 1 or args.eval_examples < 1:
        parser.error("--ticks and --eval-examples must be positive")
    settings = study_settings(args.dataset_root, args.seeds, args.ticks, args.max_length, args.eval_examples)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "study.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != settings:
            raise ValueError(f"existing study settings differ in {args.output}")
    else:
        _write_run(manifest, [settings])

    for seed in args.only_seeds or args.seeds:
        pending = [
            (args.output / f"seed{seed}-{name}.jsonl", CASES[name])
            for name in args.only_cases
            if not (args.output / f"seed{seed}-{name}.jsonl").exists()
        ]
        if not pending:
            continue
        backend = get_backend(
            MODEL, seed, dataset_dir=str((args.dataset_root / f"dolly-seed{seed}").resolve()),
            max_length=args.max_length, eval_max_examples=args.eval_examples,
        )
        study = SeedStudy(backend, seed, args.ticks)
        for path, case in pending:
            if path.exists():
                continue
            started = perf_counter()
            print(f"Running {path.stem}", flush=True)
            _write_run(path, study.run(*case))
            print(f"Completed {path.stem} in {perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
