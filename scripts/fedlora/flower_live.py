"""Collect actual Flower replies across server update boundaries."""

from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from math import isfinite
from time import monotonic, sleep

from flwr.serverapp import Grid

from .adapters import Adapter, payload_bytes
from .flower_records import read_training_result, train_message
from .influence import CommitMeasurement
from .profiles import Profile, precision_metadata
from .simulation import Evaluate, Job, Reply, RunConfig, SaveFinal, UpdateBuffer
from .telemetry import EventSink


@dataclass(frozen=True)
class LiveSettings:
    reply_timeout: float = 120.0
    buffer_wait: float = 1.0
    reply_delay: float = 0.0

    def __post_init__(self) -> None:
        values = (self.reply_timeout, self.buffer_wait, self.reply_delay)
        if not all(isfinite(value) and value >= 0.0 for value in values) or self.reply_timeout == 0.0:
            raise ValueError("live reply timeout must be positive and all live times finite and non-negative")


@dataclass(frozen=True)
class Pending:
    node: int
    job: Job
    sent_at: float

    @property
    def client_id(self) -> int:
        return self.job.profile.client_id


def run_live(
    grid: Grid,
    config: RunConfig,
    settings: LiveSettings,
    nodes: dict[int, Profile],
    initial: Adapter,
    evaluate: Evaluate,
    *,
    measure: bool = False,
    emit: EventSink | None = None,
    save_final: SaveFinal | None = None,
    clock: Callable[[], float] = monotonic,
    pause: Callable[[float], None] = sleep,
) -> Iterator[dict]:
    if config.synchronous:
        raise ValueError("live transport requires a versioned SVD aggregation method")
    buffer = UpdateBuffer(config, initial, settings.buffer_wait)
    pending: dict[str, Pending] = {}
    attempts = dict.fromkeys(nodes, 0)
    influence = {profile.client_id: 0.0 for profile in nodes.values()}
    outcomes: Counter[str] = Counter()
    yield {"event": "initial", "version": 0, **precision_metadata(nodes.values()), **evaluate(initial)}

    def result_event(task: Pending, status: str, now: float, **details) -> dict:
        outcomes[status] += 1
        return {
            "event": "result", "status": status, "client": task.client_id,
            "attempt": task.job.tick, "dispatch_version": task.job.version,
            "server_version": buffer.version, "elapsed_seconds": now - task.sent_at,
            **details,
        }

    while True:
        messages = grid.pull_messages(tuple(pending)) if pending else ()
        for message in messages:
            message_id = message.metadata.reply_to_message_id
            task = pending.get(message_id)
            if task is None or message.metadata.src_node_id != task.node:
                continue
            del pending[message_id]
            now = clock()
            if now - task.sent_at >= settings.reply_timeout:
                yield result_event(task, "timed-out", now)
                continue
            if not message.has_content():
                reason = message.error.reason if message.has_error() else "reply has no content"
                yield result_event(task, "client-error", now, reason=reason)
                continue
            try:
                result = read_training_result(message, task.job)
                task.job.validate(result.adapter)
            except (KeyError, TypeError, ValueError) as error:
                yield result_event(task, "invalid", now, reason=str(error))
                continue
            reason = buffer.offer(Reply(task.job, result.adapter), now)
            yield result_event(
                task, reason or "buffered", now, age=buffer.version - task.job.version,
                adapter_upload_bytes=payload_bytes(result.adapter),
                input_tokens=result.input_tokens, supervised_tokens=result.supervised_tokens,
                frozen_parameter_bytes=result.frozen_parameter_bytes,
            )

        now = clock()
        for message_id, task in list(pending.items()):
            if now - task.sent_at >= settings.reply_timeout:
                del pending[message_id]
                yield result_event(task, "timed-out", now)

        done = not pending and all(count >= config.ticks for count in attempts.values())
        policy_log: dict[int, dict[str, float]] = {}
        measurement = CommitMeasurement() if measure else None
        accepted = buffer.commit(
            now, force=done, policy_log=policy_log, measurement=measurement, emit=emit,
        )
        if accepted:
            yield {
                "event": "commit", "version": buffer.version, "accepted_ages": accepted,
                "update_policy": policy_log,
                **(measurement.record(influence) if measurement is not None else {}),
            }
        if done:
            break

        busy = {task.node for task in pending.values()}
        outgoing = [
            Pending(node, buffer.job(profile, attempts[node]), now)
            for node, profile in nodes.items()
            if node not in busy and attempts[node] < config.ticks
            and not buffer.has_client(profile.client_id)
        ]
        if outgoing:
            ids = list(grid.push_messages([
                train_message(
                    task.node, task.job, ttl=settings.reply_timeout,
                    reply_delay=task.job.profile.delay_ticks * settings.reply_delay,
                )
                for task in outgoing
            ]))
            if not ids:
                ids = [""] * len(outgoing)
            for task, message_id in zip(outgoing, ids, strict=True):
                attempts[task.node] += 1
                if not message_id:
                    yield result_event(task, "dispatch-rejected", clock())
                    continue
                pending[message_id] = task
                yield {
                    "event": "dispatch", "client": task.client_id, "attempt": task.job.tick,
                    "dispatch_version": task.job.version,
                    "adapter_download_bytes": payload_bytes(task.job.initial),
                }

        pause(0.1)

    metrics = evaluate(buffer.current)
    if save_final is not None:
        save_final(buffer.version, buffer.current)
    yield {
        "event": "final", "version": buffer.version, "attempted": sum(attempts.values()),
        "outcomes": dict(outcomes), **metrics,
    }
