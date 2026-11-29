"""Shared server loop for sequential runs and Flower transport."""

from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .adapters import Adapter, Factors, check_adapter, payload_bytes, project, refactor, stack, update_norm
from .profiles import OUTAGE_PATTERNS, Profile, device_profiles, lost_uploads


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
        if self.method not in ("fedit", "dense", "compact"):
            raise ValueError(f"unknown aggregation method: {self.method}")
        if self.outages not in OUTAGE_PATTERNS or not 0 <= self.dropout_rate <= 1:
            raise ValueError("invalid outage pattern or probability")
        if self.seed < 0 or self.ticks < 1 or not 1 <= self.global_rank <= 16:
            raise ValueError("invalid seed, ticks or global rank")
        if self.method != "fedit" and self.global_rank != 16:
            raise ValueError("mixed-rank clients require server rank 16")
        if self.buffer_size < 1 or min(self.max_wait, self.max_age, self.example_cap) < 0:
            raise ValueError("invalid buffer bounds")
        if any(not isfinite(value) or value < 0 for value in (self.clip_norm, self.staleness_power)):
            raise ValueError("invalid clipping or staleness setting")


@dataclass(frozen=True)
class Job:
    profile: Profile
    tick: int
    version: int
    initial: Adapter


@dataclass(frozen=True)
class Reply:
    job: Job
    trained: Adapter


@dataclass(frozen=True)
class TrainingResult:
    adapter: Adapter
    input_tokens: int = 0
    supervised_tokens: int = 0


TrainBatch = Callable[[Sequence[Job]], dict[int, TrainingResult]]
Evaluate = Callable[[Adapter], dict[str, float | int]]


def apply_updates(
    current: Adapter,
    version: int,
    replies: Sequence[Reply],
    config: RunConfig,
    *,
    policy_log: dict[int, dict[str, float]] | None = None,
) -> Adapter:
    if config.method == "fedit":
        total = sum(reply.job.profile.examples for reply in replies)
        return {
            name: Factors(
                sum(reply.trained[name].a * (reply.job.profile.examples / total) for reply in replies),
                sum(reply.trained[name].b * (reply.job.profile.examples / total) for reply in replies),
            )
            for name in current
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
        return Job(profile, tick, self.version, project(self.current, profile.rank))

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
    ) -> dict[int, int]:
        ready = (
            force or self.config.method == "fedit" or len(self._replies) >= self.config.buffer_size
            or now - self._opened_at >= self.max_wait
        )
        if not self._replies or not ready:
            return {}
        ages = {client: self.version - reply.job.version for client, reply in self._replies.items()}
        self.current = apply_updates(
            self.current, self.version, list(self._replies.values()), self.config, policy_log=policy_log
        )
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
) -> Iterator[dict]:
    fixed_rank = config.global_rank if config.method == "fedit" else None
    if profiles is None:
        profiles = device_profiles(fixed_rank=fixed_rank)
    lost = lost_uploads(profiles, config.ticks, config.outages, config.dropout_rate, config.seed)
    max_delay = max(profile.delay_ticks for profile in profiles) if fixed_rank is None else 0
    arrivals: dict[int, list[Reply]] = defaultdict(list)
    buffer = UpdateBuffer(config, initial, config.max_wait)
    yield {"tick": -1, "version": buffer.version, **evaluate(initial)}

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
            if (tick, client_id) in lost:
                dropped.append(client_id)
                continue
            try:
                check_adapter(adapter, job.initial)
            except ValueError:
                invalid.append(client_id)
                continue
            delay = job.profile.delay_ticks if fixed_rank is None else 0
            arrivals[tick + delay].append(Reply(job, adapter))

        ready = arrivals.pop(tick, [])
        repeated = []
        expired = []
        for reply in ready:
            client_id = reply.job.profile.client_id
            reason = buffer.offer(reply, tick)
            if reason == "expired":
                expired.append(client_id)
            if reason == "repeated":
                repeated.append(client_id)

        policy_log = {} if record_policy else None
        last_tick = tick == config.ticks + max_delay - 1
        accepted = buffer.commit(tick, force=last_tick, policy_log=policy_log)

        should_evaluate = bool(accepted) if evaluate_on_commit else last_tick
        metrics = evaluate(buffer.current) if should_evaluate else {}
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
            "input_tokens": sum(result.input_tokens for result in trained.values()),
            "supervised_tokens": sum(result.supervised_tokens for result in trained.values()),
            "adapter_upload_bytes": sum(
                payload_bytes(result.adapter)
                for client, result in trained.items()
                if client not in dropped
            ),
            **metrics,
        }
