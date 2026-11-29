"""Measure matched client training costs in fresh single-threaded CPU workers."""

import argparse
from importlib.metadata import version
import json
import os
import platform
from pathlib import Path

from .dropout_study import _write_run
from .matched_study import load_reference
from .profiles import device_profiles
from .system_profile import _isolated, _profile_client


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("outputs/matched-fp32"))
    parser.add_argument("--dataset-root", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--samples", type=int, default=3, help="repeat the identical local job in each fresh process")
    args = parser.parse_args()
    matched, fingerprint = load_reference(args.reference, args.dataset_root)
    seed = matched["seeds"][0] if args.seed is None else args.seed
    if seed not in matched["seeds"] or args.samples < 1:
        parser.error("--seed must be a matched seed and --samples must be positive")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    settings = {
        "reference_sha256": fingerprint, "model": matched["model"], "seed": seed,
        "split_manifest_sha256": matched["split_manifest_sha256"][str(seed)],
        "max_length": matched["max_length"], "samples": args.samples, "threads": 1,
        "platform": platform.system(), "architecture": platform.machine(), "python": platform.python_version(),
        "packages": {name: version(name) for name in ("torch", "transformers", "peft", "bitsandbytes", "numpy")},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    costs = {"settings": settings, "clients": {}}
    if args.output.exists():
        costs = json.loads(args.output.read_text(encoding="utf-8"))
        if costs["settings"] != settings:
            raise ValueError(f"existing cost settings differ in {args.output}")
    dataset = str((args.dataset_root / f"dolly-seed{seed}").resolve())
    for client in device_profiles():
        entries = costs["clients"].setdefault(str(client.client_id), {})
        for profile_name in ("fp32", "fp16", "mixed"):
            profile = device_profiles(precision_profile=profile_name)[client.client_id]
            if profile.precision in entries:
                continue
            print(f"Profiling client {client.client_id}, {profile.precision}", flush=True)
            _, _, stats = _isolated(
                _profile_client, dataset, seed, client.client_id, matched["max_length"],
                profile_name, matched["model"], args.samples,
            )
            entries[profile.precision] = stats
            _write_run(args.output, [costs])


if __name__ == "__main__":
    main()
