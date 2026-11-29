"""Confirm a locked clipping bound on two fresh outage schedules per Dolly split."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from .clip_study import (
    MAX_GINI_INCREASE, REFERENCE, STRESS_RATE, MeasuredCase, _record_settings, config_for,
    locked_selection, run_measured_cases, study_settings,
)


CANDIDATE = "0.75"
BOUNDS = (REFERENCE, CANDIDATE)
OUTAGE_SEED_OFFSETS = (30_000, 40_000)


def confirmation_settings(
    reference: Path, policy: Path, original: Path, refinement: Path, data: Path,
) -> tuple[dict, dict]:
    expected, matched = study_settings(reference, policy, data, original)
    raw = (refinement / "study.json").read_bytes()
    if json.loads(raw) != expected:
        raise ValueError("the refinement settings differ from the matched reference")
    selection_path = refinement / "selection.json"
    selection_raw = selection_path.read_bytes()
    selection = locked_selection(refinement, policy, data, matched, original)
    if json.loads(selection_raw) != selection:
        raise ValueError("the refinement lock does not match the tuning traces")
    return {
        "reference_sha256": expected["reference_sha256"],
        "refinement_sha256": sha256(raw).hexdigest(),
        "refinement_selection_sha256": sha256(selection_raw).hexdigest(),
        "candidate": CANDIDATE,
        "reference": REFERENCE,
        "max_gini_increase": MAX_GINI_INCREASE,
        "dropout_rate": STRESS_RATE,
        "outage_seeds": {
            str(seed): [seed + offset for offset in OUTAGE_SEED_OFFSETS]
            for seed in matched["seeds"]
        },
    }, matched


def confirmation_path(directory: Path, seed: int, outage_seed: int, bound: str) -> Path:
    return directory / f"seed{seed}-drop{outage_seed}-clip-{bound}.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("outputs/matched-fp32"))
    parser.add_argument("--policy", type=Path, default=Path("outputs/policy-ablation"))
    parser.add_argument("--original", type=Path, default=Path("outputs/clipping-study"))
    parser.add_argument("--refinement", type=Path, default=Path("outputs/clipping-refinement"))
    parser.add_argument("--dataset-root", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicate", type=int, choices=(1, 2), help="run one schedule per split")
    args = parser.parse_args()
    settings, matched = confirmation_settings(
        args.reference, args.policy, args.original, args.refinement, args.dataset_root,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    _record_settings(args.output / "study.json", settings)
    schedule_count = sum(len(schedules) for schedules in settings["outage_seeds"].values())
    print(f"Locked candidate {CANDIDATE} against {REFERENCE} on {schedule_count} fresh schedules", flush=True)
    cases = {
        seed: [
            MeasuredCase(
                confirmation_path(args.output, seed, outage_seed, bound),
                config_for(matched, seed, "stress", bound), outage_seed, f"confirmation:{outage_seed}:{bound}",
            )
            for replicate, outage_seed in enumerate(settings["outage_seeds"][str(seed)], start=1)
            if args.replicate is None or replicate == args.replicate
            for bound in BOUNDS
        ]
        for seed in matched["seeds"]
    }
    run_measured_cases(args.output, args.policy, args.dataset_root, matched, settings["reference_sha256"], cases)


if __name__ == "__main__":
    main()
