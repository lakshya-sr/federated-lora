"""ServerApp transport for the shared five-device experiment."""

import json
import logging
from contextlib import ExitStack, nullcontext
from dataclasses import asdict
from pathlib import Path
from itertools import cycle, islice
from collections.abc import Sequence
from threading import Lock

from flwr.app import Context
from flwr.serverapp import Grid, ServerApp

from ..adapters import Adapter
from ..backends import get_backend
from ..aggregation import FIXED_RANK_METHODS, FLOWER_METHODS, ROUND_METHODS
from ..checkpoint import TEXT_MODELS, ModelConfig, save_checkpoint
from ..demos.llama import MODEL as LLAMA_MODEL
from ..influence import BackgroundDiagnostics
from ..flower_live import LiveSettings, run_live
from ..flower_records import read_training_result, train_message
from ..profiles import configure_devices, device_profiles
from ..simulation import DemoRunConfig, Job, RunConfig, TrainingResult, simulate
from ..telemetry import file_sink


app = ServerApp()
logger = logging.getLogger(__name__)


@app.main()
def main(grid: Grid, context: Context) -> None:
    options = context.run_config
    emit = file_sink(str(options.get("telemetry-path", "")))
    model = str(options["model"])
    llama = model == LLAMA_MODEL
    demo = llama or (model == "tinystories" and bool(options["dataset-dir"]) and bool(options.get("tinystories-demo", False)))
    precision_profile = str(options.get("precision-profile", "fp32"))
    if model in ("fixture", LLAMA_MODEL) and precision_profile != "fp32":
        raise ValueError(f"{model} requires the fp32 precision profile")
    method = str(options["method"])
    transport = str(options["transport-mode"])
    if method not in FLOWER_METHODS:
        raise ValueError(f"unknown aggregation method: {method}")
    if transport not in ("trace", "live"):
        raise ValueError("transport-mode must be trace or live")
    if transport == "live" and method in ROUND_METHODS:
        raise ValueError("buffered transport requires a versioned SVD aggregation method")
    with ExitStack() as stack:
        save_commit = None
        if llama:
            from ..demos.llama.export import open_publisher

            keys = ("llama-source", "llama-bundle", "llama-adapters")
            if not all(options.get(key) for key in keys):
                raise ValueError("stories-llama requires llama-source, llama-bundle and llama-adapters")
            converter = str(options.get("llama-cpp") or "")
            source, bundle, output = (Path(str(options[key])) for key in keys)
            publisher = stack.enter_context(
                open_publisher(source, bundle, output, Path(converter) if converter else None)
            )
            save_commit = publisher.submit
        _run(grid, options, model, demo, precision_profile, transport, method, emit, save_commit)


def _run(grid, options, model, demo, precision_profile, transport, requested_method, emit, save_commit):
    seed = int(options["seed"])
    backend = get_backend(
        model,
        seed,
        dataset_dir=str(options["dataset-dir"]),
        max_length=int(options["max-length"]),
        eval_max_examples=int(options["eval-max-examples"]),
        learning_rate=float(options["learning-rate"]),
        tinystories_demo=demo,
        profile_role="flower-server",
        llama_bundle=str(options.get("llama-bundle", "")),
    )
    nodes = sorted(grid.get_node_ids())
    counts = backend.counts
    if options["dataset-dir"]:
        if len(nodes) != len(counts):
            raise ValueError(f"the prepared split expects {len(counts)} Flower nodes, got {len(nodes)}")
    else:
        counts = tuple(islice(cycle(counts), len(nodes)))
    fixed_rank = 8 if requested_method in FIXED_RANK_METHODS else None
    profiles = device_profiles(
        fixed_rank=fixed_rank,
        counts=counts,
        precision_profile=precision_profile,
    )
    profiles = configure_devices(
        profiles, str(options.get("device-ranks", "")), str(options.get("device-steps", "")),
        str(options.get("device-delays", "")), fixed_rank=fixed_rank,
    )
    automatic = requested_method == "auto"
    method = requested_method
    if automatic:
        if transport == "live":
            method, reason = "compact", "live-versioned-replies"
        elif all(profile.rank == 8 for profile in profiles):
            method, reason = "fedit", "rank-8-roster"
        else:
            method, reason = "flexlora", "ranks-outside-fixed-rank-8"

    config_type = DemoRunConfig if demo else RunConfig
    config = config_type(
        seed=seed,
        ticks=int(options["ticks"]),
        method=method,
        outages=str(options["outages"]),
        dropout_rate=float(options["dropout-rate"]),
        global_rank=8 if method in FIXED_RANK_METHODS else 16,
        buffer_size=int(options["buffer-size"]),
        max_age=int(options["max-staleness"]),
        max_wait=int(options.get("buffer-wait-ticks", 1)),
        example_cap=int(options["example-cap"]),
        clip_norm=float(options["clip-norm"]),
        staleness_power=float(options["staleness-power"]),
    )
    output_lock = Lock()

    def print_row(row: dict) -> None:
        line = json.dumps(row, sort_keys=True)
        with output_lock:
            print(line, flush=True)

    if automatic:
        selection = {
            "event": "aggregation-selection", "requested_method": requested_method,
            "selected_method": method, "transport": transport, "reason": reason,
            "configured_ranks": [profile.rank for profile in profiles],
        }
        print_row(selection)
        if emit is not None:
            emit(selection)

    roster = dict(zip(nodes, profiles, strict=True))
    if emit is not None:
        emit({"event": "roster", "profiles": [asdict(profile) for profile in profiles]})

    def train_batch(jobs: Sequence[Job]) -> dict[int, TrainingResult]:
        by_client = {job.profile.client_id: job for job in jobs}
        requests = [train_message(node, by_client[profile.client_id]) for node, profile in roster.items()]

        if emit is not None:
            for job in jobs:
                emit({
                    "event": "dispatch", "client": job.profile.client_id, "attempt": job.tick,
                    "dispatch_version": job.version, "adapter_download_bytes": job.download_bytes(),
                })
        trained = {}
        failures = {}
        for response in grid.send_and_receive(requests, timeout=120):
            profile = roster.get(response.metadata.src_node_id)
            if profile is None or profile.client_id in trained:
                continue
            if not response.has_content():
                if response.has_error():
                    failures[profile.client_id] = ("client-error", response.error.reason)
                continue
            try:
                trained[profile.client_id] = read_training_result(
                    response, by_client[profile.client_id]
                )
            except (KeyError, TypeError, ValueError) as error:
                failures[profile.client_id] = ("invalid", str(error))
                logger.warning("Rejected training reply from client %s: %s", profile.client_id, error)
        if emit is not None:
            for client_id in sorted(by_client.keys() - trained.keys()):
                job = by_client[client_id]
                status, reason = failures.get(client_id, ("missing", ""))
                emit({
                    "event": "result", "status": status, "reason": reason, "client": client_id,
                    "attempt": job.tick, "dispatch_version": job.version,
                })
        return trained

    initial = backend.initial_adapter(config.global_rank)
    measure = bool(options["measure"])
    checkpoint_path = str(options.get("checkpoint-path", ""))

    def save_final(version: int, adapter: Adapter) -> None:
        if version > 0:
            save_checkpoint(Path(checkpoint_path), ModelConfig(
                model, config.seed, int(options["max-length"]),
                method, version, dolly=bool(options["dataset-dir"]),
            ), adapter)

    checkpoint = save_final if checkpoint_path and model in TEXT_MODELS else None
    version = 0
    background = BackgroundDiagnostics(emit or print_row, (p.client_id for p in profiles)) if demo else nullcontext()
    with background as diagnostics:
        if transport == "live":
            settings = LiveSettings(
                reply_timeout=float(options["live-reply-timeout"]),
                buffer_wait=float(options["live-buffer-wait"]),
                reply_delay=float(options["live-reply-delay"]),
            )
            rows = run_live(
                grid, config, settings, roster, initial, backend.evaluate, measure=measure, emit=emit,
                save_final=checkpoint, save_commit=save_commit, diagnostics=diagnostics, adaptive_svd=automatic,
            )
        else:
            rows = simulate(
                config, initial, train_batch, backend.evaluate, profiles=profiles, measure=measure,
                record_policy=emit is not None, emit=emit, save_final=checkpoint,
                save_commit=save_commit, diagnostics=diagnostics,
            )
        for row in rows:
            print_row(row)
            if emit is not None:
                emit({"event": "initial" if row.get("tick") == -1 else "tick", **row})
                version = row.get("version", version)
    if emit is not None and transport == "trace":
        emit({"event": "final", "version": version})
