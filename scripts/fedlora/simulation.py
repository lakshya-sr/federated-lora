"""Shared server loop for sequential runs and Flower transport."""

from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import numpy as np

from .adapters import Adapter, Factors, check_adapter, payload_bytes, project, refactor, stack, update_norm
from .baselines import (
    FEDERATED_METHODS, FIXED_RANK_METHODS, ROUND_METHODS, flexlora, fresh_adapter,
    padded_factor_mean, stack_flora,
)
from .influence import CommitMeasurement, adapter_distance
from .profiles import OUTAGE_PATTERNS, Profile, device_profiles, lost_uploads, precision_metadata
from .telemetry import EventSink


@dataclass(frozen=True)
class RunConfig:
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
        return self.global_rank if self.method in FIXED_RANK_METHODS else None

    @property
    def synchronous(self) -> bool:
        return self.method in ROUND_METHODS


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
        if self.method == "ffa-lora" and any(
            not np.array_equal(trained[name].a, factors.a) for name, factors in self.initial.items()
        ):
            raise ValueError("FFA-LoRA client changed a frozen A factor")

    def upload_bytes(self, trained: Adapter) -> int:
        if self.method == "ffa-lora":
            return sum(factors.b.nbytes for factors in trained.values())
        return payload_bytes(trained)

    def download_bytes(self) -> int:
        if self.method == "flora":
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
) -> Adapter:
    if config.synchronous:
        total = sum(reply.job.profile.examples for reply in replies)
        clients = [(reply.job.profile.examples / total, reply.trained) for reply in replies]
        if config.method == "flora":
            return stack_flora(current if version else None, clients)
        if config.method == "flexlora":
            return flexlora(clients, config.global_rank)
        if config.method == "fedit-padded":
            return padded_factor_mean(clients, config.global_rank)
        return {
            name: Factors(
                factors.a if config.method == "ffa-lora" else sum(weight * adapter[name].a for weight, adapter in clients),
                sum(weight * adapter[name].b for weight, adapter in clients),
            )
            for name, factors in current.items()
        }

    counts = [reply.job.profile.examples for reply in replies]
    if config.example_cap:
        counts = [min(count, config.example_cap) for count in counts]
    total = sum(counts)
    weighted_deltas = []
    for count, reply in zip(counts, replies):
        delta = {
            name: stack([(1.0, reply.trained[name]), (-1.0, dispatched)])
            for name, dispatched in reply.job.initial.items()
        }
        base_weight = count / total
        discount = (1 + version - reply.job.version) ** -config.staleness_power
        norm = update_norm(delta) if config.clip_norm or policy_log is not None else 0.0
        clip_factor = config.clip_norm / norm if 0 < config.clip_norm < norm else 1.0
        weight = base_weight * discount * clip_factor
        if policy_log is not None:
            policy_log[reply.job.profile.client_id] = {
                "base_weight": base_weight,
                "staleness_factor": discount,
                "clip_factor": clip_factor,
                "update_norm": norm,
                "effective_weight": weight,
            }
        weighted_deltas.append((weight, delta))

    return {
        name: refactor(
            stack([(1.0, factors)] + [(weight, delta[name]) for weight, delta in weighted_deltas]),
            config.global_rank,
            compact=config.method == "compact",
        )
        for name, factors in current.items()
    }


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
        if self.config.method == "flora":
            initial = fresh_adapter(self.current, profile.rank, self.config.seed, tick, profile.client_id)
            return Job(profile, tick, self.version, initial, "flora", self.current if self.version else None)
        if self.config.method == "fedit-padded":
            initial = {
                name: Factors(factors.a[:profile.rank].copy(), factors.b[:, :profile.rank].copy())
                for name, factors in self.current.items()
            }
            return Job(profile, tick, self.version, initial, self.config.method)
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
        started = perf_counter() if measurement is not None else 0.0
        published = apply_updates(previous, self.version, replies, self.config, policy_log=policy_log)
        if measurement is not None:
            elapsed = perf_counter() - started
            omitted = {}
            for index, reply in enumerate(replies):
                retained = replies[:index] + replies[index + 1:]
                counterfactual = apply_updates(previous, self.version, retained, self.config) if retained else previous
                omitted[reply.job.profile.client_id] = adapter_distance(published, counterfactual)
            measurement.aggregation_seconds = elapsed
            measurement.leave_one_out = omitted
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
    yield {"tick": -1, "version": buffer.version, **precision_metadata(profiles), **evaluate(initial)}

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
        )
        elapsed = perf_counter() - started if time_aggregation else 0.0

        should_evaluate = checkpoint_each_tick or (bool(accepted) if evaluate_on_commit else last_tick)
        metrics = evaluate(buffer.current) if should_evaluate else {}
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
            **(measurement.record(influence) if measurement is not None and accepted else {}),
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
    if save_final is not None:
        save_final(buffer.version, buffer.current)
