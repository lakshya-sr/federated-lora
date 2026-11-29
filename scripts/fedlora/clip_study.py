"""Select a clipping bound on paired 30% traces and evaluate it at 50% loss."""

import argparse
import json
from dataclasses import asdict, replace
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import mean
from time import perf_counter

from .backends import get_backend
from .dropout_report import _stats, paired_perplexity
from .dropout_study import _write_run
from .influence_report import _measurements
from .matched_report import _read_case, _split_sizes
from .matched_study import SeedStudy, load_reference
from .policy_report import _policies
from .policy_study import ablation_configs
from .profiles import device_profiles
from .training_cache import cached_training, training_revision


REFERENCE = "0.5"
BOUNDS = {REFERENCE: 0.5, "1.0": 1.0, "2.0": 2.0, "off": 0.0}
NEW_BOUNDS = ("1.0", "2.0")
METRICS = ("global_perplexity", "worst_client_perplexity", "client_4_perplexity")
MAX_GINI_INCREASE = 0.02
STRESS_RATE = 0.50
STRESS_SEED_OFFSET = 10_000


def run_path(directory: Path, policy: Path, seed: int, phase: str, bound: str) -> Path:
    endpoints = {REFERENCE: "reference", "off": "no-clip"}
    if phase == "tune" and bound in endpoints:
        return policy / f"seed{seed}-{endpoints[bound]}.jsonl"
    return directory / f"seed{seed}-{phase}-clip-{bound}.jsonl"


def config_for(matched: dict, seed: int, phase: str, bound: str):
    base = ablation_configs(matched, seed)["reference"]
    rate = base.dropout_rate if phase == "tune" else STRESS_RATE
    return replace(base, clip_norm=BOUNDS[bound], dropout_rate=rate)


def schedule_seed(seed: int, phase: str) -> int:
    return seed if phase == "tune" else seed + STRESS_SEED_OFFSET


def study_settings(reference: Path, policy: Path, data: Path) -> tuple[dict, dict]:
    matched, fingerprint = load_reference(reference, data)
    raw = (policy / "study.json").read_bytes()
    policy_settings = json.loads(raw)
    seeds = matched["seeds"]
    expected = {
        str(seed): {name: asdict(config) for name, config in ablation_configs(matched, seed).items()}
        for seed in seeds
    }
    if policy_settings != {"reference_sha256": fingerprint, "seeds": seeds, "runs": expected}:
        raise ValueError("the policy study does not match the FP32 benchmark")
    return {
        "reference_sha256": fingerprint,
        "policy_sha256": sha256(raw).hexdigest(),
        "seeds": seeds,
        "bounds": BOUNDS,
        "tuning_candidates": [REFERENCE, *NEW_BOUNDS],
        "max_gini_increase": MAX_GINI_INCREASE,
        "stress_rate": STRESS_RATE,
        "stress_seed_offset": STRESS_SEED_OFFSET,
        "endpoint_sha256": {
            str(seed): {
                bound: sha256(run_path(policy, policy, seed, "tune", bound).read_bytes()).hexdigest()
                for bound in (REFERENCE, "off")
            }
            for seed in seeds
        },
    }, matched


def _read_run(path: Path, matched: dict, seed: int, phase: str, bound: str, sizes: tuple) -> tuple[dict, list]:
    config = config_for(matched, seed, phase, bound)
    scores = _read_case(
        path, seed, ["compact", "correlated", "native"], matched, sizes, 0.10,
        config=config, outage_seed=schedule_seed(seed, phase),
    )
    measured, trace = _measurements(path)
    return {**scores, **measured, **_policies(path, config, sizes[2])}, trace


def summarize_phase(
    directory: Path, policy: Path, data: Path, matched: dict, phase: str, bounds: tuple[str, ...],
) -> dict:
    runs = {bound: {} for bound in bounds}
    for seed in matched["seeds"]:
        sizes = _split_sizes(data, seed, matched["split_manifest_sha256"][str(seed)])
        baseline, tune_trace = _read_run(run_path(directory, policy, seed, "tune", REFERENCE),
                                        matched, seed, "tune", REFERENCE, sizes)
        base_trace = tune_trace if phase == "tune" else None
        for bound in bounds:
            if phase == "tune" and bound == REFERENCE:
                runs[bound][seed] = baseline
                continue
            path = run_path(directory, policy, seed, phase, bound)
            result, trace = _read_run(path, matched, seed, phase, bound, sizes)
            if base_trace is None:
                base_trace = trace
            if (
                trace != base_trace or result["training_tokens_by_tick"] != baseline["training_tokens_by_tick"]
                or any(not isclose(value, baseline["initial"][key], rel_tol=1e-8)
                       for key, value in result["initial"].items())
            ):
                raise ValueError(f"seed {seed}, {phase}, {bound} uses a different workload or initialization")
            runs[bound][seed] = result

    conditions = {}
    for bound, entries in runs.items():
        values = list(entries.values())
        paired = paired_perplexity(entries, runs[REFERENCE])
        gini_delta = {seed: run["gini"] - runs[REFERENCE][seed]["gini"] for seed, run in entries.items()}
        conditions[bound] = {
            "final": {metric: _stats([run["final"][metric] for run in values]) for metric in METRICS},
            "gini": _stats([run["gini"] for run in values]),
            "paired_perplexity": paired,
            "paired_gini": {"difference": _stats(list(gini_delta.values())), "per_seed": gini_delta},
            **{key: sum(run[key] for run in values) for key in ("accepted", "clipped", "stale", "dropped")},
            "per_seed": entries,
        }
    return conditions


def choose_bound(conditions: dict, allowance: float = MAX_GINI_INCREASE) -> str:
    baseline_gini = conditions[REFERENCE]["gini"]["mean"]
    eligible = [
        bound for bound in (REFERENCE, *NEW_BOUNDS)
        if conditions[bound]["gini"]["mean"] <= baseline_gini + allowance
    ]
    return min(eligible, key=lambda bound: (conditions[bound]["final"]["worst_client_perplexity"]["mean"], BOUNDS[bound]))


def locked_selection(directory: Path, policy: Path, data: Path, matched: dict) -> dict:
    tune = summarize_phase(directory, policy, data, matched, "tune", tuple(BOUNDS))
    return {
        "selected": choose_bound(tune),
        "max_gini_increase": MAX_GINI_INCREASE,
        "tuning_trace_sha256": {
            str(seed): {
                bound: sha256(run_path(directory, policy, seed, "tune", bound).read_bytes()).hexdigest()
                for bound in BOUNDS
            }
            for seed in matched["seeds"]
        },
    }


def _record_settings(path: Path, settings: dict) -> None:
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != settings:
            raise ValueError(f"existing settings differ in {path}")
    else:
        _write_run(path, [settings])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("outputs/matched-fp32"))
    parser.add_argument("--policy", type=Path, default=Path("outputs/policy-ablation"))
    parser.add_argument("--dataset-root", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("tune", "stress"), default="tune")
    parser.add_argument("--only-seeds", nargs="+", type=int, help="run a subset of the matched seeds")
    args = parser.parse_args()
    settings, matched = study_settings(args.reference, args.policy, args.dataset_root)
    seeds = matched["seeds"]
    if args.only_seeds and not set(args.only_seeds).issubset(seeds):
        parser.error("--only-seeds must be drawn from the reference study")
    args.output.mkdir(parents=True, exist_ok=True)
    _record_settings(args.output / "study.json", settings)
    bounds = NEW_BOUNDS
    if args.phase == "stress":
        selection = locked_selection(args.output, args.policy, args.dataset_root, matched)
        _record_settings(args.output / "selection.json", selection)
        bounds = tuple(dict.fromkeys((REFERENCE, selection["selected"])))
        print(f"Locked clipping bound {selection['selected']} before stress runs", flush=True)

    revision = None
    for seed in args.only_seeds or seeds:
        pending = [
            (bound, path) for bound in bounds
            if not (path := run_path(args.output, args.policy, seed, args.phase, bound)).exists()
        ]
        if not pending:
            continue
        if revision is None:
            revision = training_revision()
        backend = get_backend(
            matched["model"], seed, dataset_dir=str((args.dataset_root / f"dolly-seed{seed}").resolve()),
            max_length=matched["max_length"], eval_max_examples=matched["eval_examples_per_split"],
        )
        initial_path = run_path(args.output, args.policy, seed, "tune", REFERENCE)
        with initial_path.open(encoding="utf-8") as handle:
            initial_holdout = json.loads(next(handle))["full_holdout"]
        study = SeedStudy(backend, seed, matched["ticks"], reference_holdout=initial_holdout)
        profiles = device_profiles(counts=backend.counts)
        for bound, path in pending:
            if path.exists():
                continue
            namespace = f"{settings['reference_sha256']}:{revision}:{seed}:{args.phase}:{bound}"
            train_batch = cached_training(backend.train, args.output / ".training-cache" / path.stem, namespace)
            started = perf_counter()
            print(f"Running {path.stem}", flush=True)
            rows = study.run_federated(
                config_for(matched, seed, args.phase, bound), profiles,
                measure=True, train_batch=train_batch, outage_seed=schedule_seed(seed, args.phase),
            )
            _write_run(path, rows)
            print(f"Completed {path.stem} in {perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
