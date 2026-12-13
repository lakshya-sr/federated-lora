"""Shared server loop for sequential runs and Flower transport."""

from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from math import isfinite
from time import perf_counter
from typing import ClassVar

import numpy as np

from .adapters import Adapter, check_adapter, payload_bytes, project
from .aggregation import FEDERATED_METHODS, METHODS, Merge
from .aggregation.flora import fresh_adapter
from .influence import BackgroundDiagnostics, CommitMeasurement, adapter_distance
from .profiles import OUTAGE_PATTERNS, Profile, device_profiles, lost_uploads, precision_metadata
from .telemetry import EventSink


@dataclass(frozen=True)
class RunConfig:
    dense_when_full_core: ClassVar[bool] = False
    defer_initial_validation: ClassVar[bool] = False
    seed: int = 17
    ticks: int = 8
    method: str = "compact"
    outages: str = "correlated"
    dropout_rate: float = 0.3
    global_rank: int = 16
    buffer_size: int = 3
    max_wait: int = 1
    max_age: int = 2
    example_cap: int = 25
    clip_norm: float = 1.0
    staleness_power: float = 1.0

    def __post_init__(self) -> None:
        if self.method not in FEDERATED_METHODS:
            raise ValueError(f"unknown aggregation method: {self.method}")
        if self.outages not in OUTAGE_PATTERNS or not 0 <= self.dropout_rate <= 1:
            raise ValueError("invalid outage pattern or probability")
        if self.seed < 0 or self.ticks < 1 or not 1 <= self.global_rank <= 16:
            raise ValueError("invalid seed, ticks or global rank")
        if self.fixed_rank is None and self.global_rank != 16:
            raise ValueError("mixed-rank clients require server rank 16")
        if self.buffer_size < 1 or min(self.max_wait, self.max_age, self.example_cap) < 0:
            raise ValueError("invalid buffer bounds")
        if any(not isfinite(value) or value < 0 for value in (self.clip_norm, self.staleness_power)):
            raise ValueError("invalid clipping or staleness setting")

    @property
    def fixed_rank(self) -> int | None:
        return self.global_rank if METHODS[self.method].fixed_rank else None

    @property
    def synchronous(self) -> bool:
        return METHODS[self.method].synchronous


class DemoRunConfig(RunConfig):
    dense_when_full_core = True
    # Evaluate the original adapter during finalization, outside client startup.
    defer_initial_validation = True


@dataclass(frozen=True)
class Job:
    profile: Profile
    tick: int
    version: int
    initial: Adapter
    method: str = "compact"
    backbone_delta: Adapter | None = None

    def validate(self, trained: Adapter) -> None:
        check_adapter(trained, self.initial)
        if METHODS[self.method].shared_basis and any(
            not np.array_equal(trained[name].a, factors.a) for name, factors in self.initial.items()
        ):
            raise ValueError("FFA-LoRA client changed a frozen A factor")

    def upload_bytes(self, trained: Adapter) -> int:
        if METHODS[self.method].shared_basis:
            return sum(factors.b.nbytes for factors in trained.values())
        return payload_bytes(trained)

    def download_bytes(self) -> int:
        if METHODS[self.method].reset_local:
            return payload_bytes(self.backbone_delta) if self.backbone_delta is not None else 0
        return self.upload_bytes(self.initial)


@dataclass(frozen=True)
class Reply:
    job: Job
    trained: Adapter


@dataclass(frozen=True)
class TrainingResult:
    adapter: Adapter
    input_tokens: int = 0
    supervised_tokens: int = 0
    frozen_parameter_bytes: int = 0


TrainBatch = Callable[[Sequence[Job]], dict[int, TrainingResult]]
Evaluate = Callable[[Adapter], dict[str, float | int]]
SaveFinal = Callable[[int, Adapter], None]


def apply_updates(
    current: Adapter,
    version: int,
    replies: Sequence[Reply],
    config: RunConfig,
    *,
    policy_log: dict[int, dict[str, float]] | None = None,
    adaptive_solvers: dict[str, int] | None = None,
) -> Adapter:
    return METHODS[config.method].aggregate(Merge(current, version, replies, config, policy_log, adaptive_solvers))


def _leave_one_out(
    previous: Adapter, published: Adapter, version: int, replies: list[Reply], config: RunConfig,
    *, adaptive_svd: bool = False,
) -> dict[int, float]:
    omitted = {}
    for index, reply in enumerate(replies):
        retained = replies[:index] + replies[index + 1:]
        counterfactual = apply_updates(
            previous, version, retained, config, adaptive_solvers={} if adaptive_svd else None,
        ) if retained else previous
        omitted[reply.job.profile.client_id] = adapter_distance(published, counterfactual)
    return omitted


class UpdateBuffer:
    """Hold versioned client replies until a size or time limit triggers a commit."""

    def __init__(self, config: RunConfig, initial: Adapter, max_wait: float) -> None:
        self.config = config
        self.current = initial
        self.version = 0
        self.max_wait = max_wait
        self._opened_at = 0.0
        self._replies: dict[int, Reply] = {}

    def job(self, profile: Profile, tick: int) -> Job:
        if METHODS[self.config.method].reset_local:
            initial = fresh_adapter(self.current, profile.rank, self.config.seed, tick, profile.client_id)
            return Job(profile, tick, self.version, initial, self.config.method, self.current if self.version else None)
        return Job(profile, tick, self.version, project(self.current, profile.rank), self.config.method)

    def has_client(self, client_id: int) -> bool:
        return client_id in self._replies

    def offer(self, reply: Reply, now: float) -> str | None:
        client_id = reply.job.profile.client_id
        if self.version - reply.job.version > self.config.max_age:
            return "expired"
        if self.has_client(client_id):
            return "repeated"
        if not self._replies:
            self._opened_at = now
        self._replies[client_id] = reply
        return None

    def commit(
        self,
        now: float,
        *,
        force: bool = False,
        policy_log: dict[int, dict[str, float]] | None = None,
        measurement: CommitMeasurement | None = None,
        emit: EventSink | None = None,
        defer_influence: bool = False,
        routing: dict | None = None,
    ) -> dict[int, int]:
        ready = (
            force or self.config.synchronous or len(self._replies) >= self.config.buffer_size
            or now - self._opened_at >= self.max_wait
        )
        if not self._replies or not ready:
            return {}
        ages = {client: self.version - reply.job.version for client, reply in self._replies.items()}
        if emit is not None:
            emit({
                "event": "aggregate-start", "version": self.version + 1,
                "accepted_ages": ages,
                "accepted_attempts": {client: reply.job.tick for client, reply in self._replies.items()},
            })
        previous, replies = self.current, list(self._replies.values())
        solver_counts = {} if routing is not None else None
        started = perf_counter() if measurement is not None or routing is not None else 0.0
        published = apply_updates(
            previous, self.version, replies, self.config, policy_log=policy_log, adaptive_solvers=solver_counts,
        )
        elapsed = perf_counter() - started if measurement is not None or routing is not None else 0.0
        if routing is not None:
            routing.update(
                aggregation_seconds=elapsed, svd_solver_layers=solver_counts,
                accepted_ranks={reply.job.profile.client_id: reply.job.profile.rank for reply in replies},
            )
        if measurement is not None:
            measurement.aggregation_seconds = elapsed
            compute = partial(
                _leave_one_out, previous, published, self.version, replies, self.config,
                adaptive_svd=routing is not None,
            )
            if defer_influence:
                measurement.deferred = compute
            else:
                measurement.leave_one_out = compute()
        self.current = published
        self._replies.clear()
        self.version += 1
        return ages


def simulate(
    config: RunConfig,
    initial: Adapter,
    train_batch: TrainBatch,
    evaluate: Evaluate,
    *,
    profiles: tuple[Profile, ...] | None = None,
    evaluate_on_commit: bool = True,
    record_policy: bool = False,
    measure: bool = False,
    checkpoint_each_tick: bool = False,
    evaluate_full: Evaluate | None = None,
    time_aggregation: bool = False,
    outage_seed: int | None = None,
    emit: EventSink | None = None,
    save_final: SaveFinal | None = None,
    save_commit: SaveFinal | None = None,
    diagnostics: BackgroundDiagnostics | None = None,
) -> Iterator[dict]:
    if profiles is None:
        profiles = device_profiles(fixed_rank=config.fixed_rank)
    schedule_seed = config.seed if outage_seed is None else outage_seed
    lost = lost_uploads(profiles, config.ticks, config.outages, config.dropout_rate, schedule_seed)
    max_delay = 0 if config.synchronous else max(profile.delay_ticks for profile in profiles)
    arrivals: dict[int, list[Reply]] = defaultdict(list)
    buffer = UpdateBuffer(config, initial, config.max_wait)
    influence = {profile.client_id: 0.0 for profile in profiles}
    report_storage = measure or any(profile.precision != "fp32" for profile in profiles)
    previews = diagnostics is not None and evaluate_on_commit and not checkpoint_each_tick and evaluate_full is None
    defer_initial = config.defer_initial_validation and diagnostics is not None
    initial_metrics = {"validation_pending": True} if defer_initial else evaluate(initial)
    yield {"tick": -1, "version": buffer.version, **precision_metadata(profiles), **initial_metrics}

    for tick in range(config.ticks + max_delay):
        jobs = {}
        if tick < config.ticks:
            jobs = {
                profile.client_id: buffer.job(profile, tick)
                for profile in profiles
            }
        trained = train_batch(list(jobs.values())) if jobs else {}
        missing = sorted(jobs.keys() - trained.keys())
        dropped = []
        invalid = []
        for client_id, result in sorted(trained.items()):
            job = jobs[client_id]
            adapter = result.adapter
            identity = {"client": client_id, "attempt": tick, "dispatch_version": job.version}
            if (tick, client_id) in lost:
                if emit is not None:
                    emit({"event": "result", "status": "dropped", **identity})
                dropped.append(client_id)
                continue
            try:
                job.validate(adapter)
            except ValueError:
                if emit is not None:
                    emit({"event": "result", "status": "invalid", **identity})
                invalid.append(client_id)
                continue
            delay = 0 if config.synchronous else job.profile.delay_ticks
            if emit is not None and delay:
                emit({"event": "result", "status": "delayed", **identity, "arrival_tick": tick + delay})
            arrivals[tick + delay].append(Reply(job, adapter))

        ready = arrivals.pop(tick, [])
        repeated = []
        expired = []
        for reply in ready:
            client_id = reply.job.profile.client_id
            reason = buffer.offer(reply, tick)
            if emit is not None:
                emit({
                    "event": "result", "status": reason or "buffered", "client": client_id,
                    "attempt": reply.job.tick, "dispatch_version": reply.job.version,
                    "age": buffer.version - reply.job.version,
                })
            if reason == "expired":
                expired.append(client_id)
            if reason == "repeated":
                repeated.append(client_id)

        policy_log = {} if record_policy else None
        measurement = CommitMeasurement() if measure else None
        last_tick = tick == config.ticks + max_delay - 1
        started = perf_counter() if time_aggregation else 0.0
        accepted = buffer.commit(
            tick, force=last_tick, policy_log=policy_log, measurement=measurement, emit=emit,
            defer_influence=diagnostics is not None,
        )
        elapsed = perf_counter() - started if time_aggregation else 0.0
        if accepted and save_commit is not None:
            save_commit(buffer.version, buffer.current)

        should_evaluate = checkpoint_each_tick or (bool(accepted) if evaluate_on_commit else last_tick)
        metrics = evaluate(buffer.current) if should_evaluate and not previews else {}
        if last_tick and evaluate_full is not None:
            metrics = {**metrics, "full_holdout": evaluate_full(buffer.current)}
        yield {
            "tick": tick,
            "version": buffer.version,
            "accepted_ages": accepted,
            "dropped": dropped,
            "missing": missing,
            "invalid": invalid,
            "expired": expired,
            "repeated": repeated,
            **({"update_policy": policy_log} if record_policy else {}),
            **(measurement.published_record(influence) if measurement is not None and accepted else {}),
            **({"aggregation_seconds": elapsed} if time_aggregation and not measure and accepted else {}),
            "input_tokens": sum(result.input_tokens for result in trained.values()),
            "supervised_tokens": sum(result.supervised_tokens for result in trained.values()),
            **({"frozen_parameter_bytes_by_client": {
                client: result.frozen_parameter_bytes for client, result in sorted(trained.items())
            }} if report_storage and trained else {}),
            "adapter_upload_bytes": sum(
                jobs[client].upload_bytes(result.adapter)
                for client, result in trained.items()
                if client not in dropped
            ),
            **({
                "adapter_download_bytes": sum(job.download_bytes() for job in jobs.values())
            } if measure or time_aggregation or config.method in ("ffa-lora", "flora", "flexlora") else {}),
            **metrics,
        }
        if diagnostics is not None and accepted:
            if measurement is not None:
                diagnostics.measure(buffer.version, measurement)
            if previews and not last_tick:
                diagnostics.preview(buffer.version, evaluate, buffer.current)
    if diagnostics is not None:
        diagnostics.finish()
        if defer_initial:
            diagnostics.report_evaluation(0, evaluate, initial)
        if previews:
            diagnostics.report_evaluation(buffer.version, evaluate, buffer.current)
    if save_final is not None:
        save_final(buffer.version, buffer.current)
