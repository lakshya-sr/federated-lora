"""Profile TinyStories clients and compare dense and compact SVD on identical replies."""

import argparse
import json
import multiprocessing
import os
import platform
import resource
import sys
from pathlib import Path
from statistics import median
from time import perf_counter, process_time
from traceback import format_exc

import numpy as np

from .adapters import Adapter, project
from .backends import get_backend
from .influence import adapter_distance
from .profiles import PRECISION_PROFILES, device_profiles
from .simulation import Job, Reply, RunConfig, apply_updates


def _peak_rss_bytes() -> int:
    high_water = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return high_water if sys.platform == "darwin" else high_water * 1024


def _worker(send, task, args) -> None:
    with send:
        try:
            send.send((True, task(*args)))
        except Exception:
            send.send((False, format_exc()))


def _isolated(task, *args):
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(send, task, args))
    process.start()
    send.close()
    try:
        with receive:
            success, result = receive.recv()
    except EOFError as error:
        raise RuntimeError(f"{task.__name__} worker exited without a result") from error
    finally:
        process.join()
    if not success or process.exitcode != 0:
        raise RuntimeError(f"{task.__name__} worker failed\n{result}")
    return result


def _profile_client(
    dataset: str, seed: int, client: int, length: int, precision_profile: str, model: str,
    training_repeats: int = 1,
) -> tuple[Adapter, Reply, dict]:
    started = perf_counter()
    backend = get_backend(model, seed, dataset_dir=dataset, max_length=length)
    profiles = device_profiles(counts=backend.counts, precision_profile=precision_profile)
    profile = profiles[client]
    initial = backend.initial_adapter(16)
    job = Job(profile, 0, 0, project(initial, profile.rank))
    ready = perf_counter()
    samples = []
    before_training = _peak_rss_bytes()
    expected_workload = None
    for _ in range(training_repeats):
        started_training = perf_counter()
        trained = backend.train(job)
        samples.append(perf_counter() - started_training)
        job.validate(trained.adapter)
        workload = (trained.input_tokens, trained.supervised_tokens, trained.frozen_parameter_bytes)
        if expected_workload is not None and workload != expected_workload:
            raise ValueError("repeated training job used a different workload")
        expected_workload = workload
    return initial, Reply(job, trained.adapter), {
        "client": client, "rank": profile.rank, "steps": profile.steps,
        "precision": profile.precision,
        "frozen_parameter_bytes": trained.frozen_parameter_bytes,
        "training_examples": profile.examples,
        "setup_seconds": ready - started, "training_seconds": median(samples),
        "training_samples_seconds": samples,
        "peak_rss_before_training_bytes": before_training,
        "peak_process_rss_bytes": _peak_rss_bytes(),
        "input_tokens": trained.input_tokens, "supervised_tokens": trained.supervised_tokens,
        "adapter_download_bytes": job.download_bytes(), "adapter_upload_bytes": job.upload_bytes(trained.adapter),
    }


def _profile_aggregation(method: str, initial: Adapter, replies: list[Reply], repeats: int) -> tuple[Adapter, dict]:
    config = RunConfig(method=method, example_cap=3000, clip_norm=0.5)
    before = _peak_rss_bytes()
    result = apply_updates(initial, 0, replies, config)
    samples = []
    cpu_samples = []
    for _ in range(repeats):
        started = perf_counter()
        cpu_started = process_time()
        result = apply_updates(initial, 0, replies, config)
        cpu_elapsed = process_time() - cpu_started
        samples.append(perf_counter() - started)
        cpu_samples.append(cpu_elapsed)
    peak = _peak_rss_bytes()
    return result, {
        "samples_seconds": samples,
        "median_seconds": median(samples),
        "median_cpu_seconds": median(cpu_samples),
        "p95_seconds": float(np.percentile(samples, 95)),
        "peak_process_rss_bytes": peak,
        "peak_rss_increase_bytes": max(0, peak - before),
    }


def profile(
    dataset: Path, seed: int, length: int, repeats: int, precision_profile: str = "fp32",
    model: str = "tinystories",
) -> dict:
    clients, replies = [], []
    initial = None
    for client_id in range(len(device_profiles())):
        print(f"Profiling client {client_id}", flush=True)
        template, reply, stats = _isolated(
            _profile_client, str(dataset), seed, client_id, length, precision_profile, model,
        )
        if initial is None:
            initial = template
        elif adapter_distance(initial, template) > 1e-7:
            raise ValueError("profile workers used different initial adapters")
        clients.append(stats)
        replies.append(reply)

    benchmarks = {}
    for name, cohort in (("two_low_rank_clients", replies[-2:]), ("all_clients", replies)):
        print(f"Profiling dense and compact SVD for {name}", flush=True)
        dense, dense_stats = _isolated(_profile_aggregation, "dense", initial, cohort, repeats)
        compact, compact_stats = _isolated(_profile_aggregation, "compact", initial, cohort, repeats)
        distance = adapter_distance(dense, compact)
        dense_norm = adapter_distance(dense, initial)
        if distance > 1e-6 * max(1.0, dense_norm):
            raise ValueError(f"dense and compact outputs diverged for {name}: Frobenius distance {distance}")
        stacked_rank = 16 + 2 * sum(reply.job.profile.rank for reply in cohort)
        layer_shapes = sorted({(pair.b.shape[0], pair.a.shape[1]) for pair in initial.values()})
        benchmarks[name] = {
            "clients": [reply.job.profile.client_id for reply in cohort],
            "input_ranks": [reply.job.profile.rank for reply in cohort],
            "stacked_rank": stacked_rank,
            "output_rank": 16, "adapted_layers": len(initial),
            "layer_shapes": layer_shapes,
            "svd_input_matrix_bytes": [
                {
                    "shape": [outputs, inputs],
                    "dense": 8 * outputs * inputs,
                    "compact": 8 * min(outputs, stacked_rank) * min(inputs, stacked_rank),
                }
                for outputs, inputs in layer_shapes
            ],
            "effective_adapter_distance": distance, "dense": dense_stats, "compact": compact_stats,
        }
    return {
        "model": model, "seed": seed, "max_length": length, "repeats": repeats,
        "precision_profile": precision_profile,
        "threads": 1, "platform": platform.system(), "architecture": platform.machine(),
        "python": platform.python_version(), "numpy": np.__version__,
        "clients": clients, "aggregation": benchmarks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--model", choices=("tinystories", "tinystories-2k"), default="tinystories")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--precision-profile", choices=PRECISION_PROFILES, default="fp32")
    args = parser.parse_args()
    if args.seed < 0 or args.repeats < 1:
        parser.error("--seed must be non-negative and --repeats must be positive")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    result = profile(
        args.dataset_dir.resolve(), args.seed, args.max_length, args.repeats, args.precision_profile, args.model,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
