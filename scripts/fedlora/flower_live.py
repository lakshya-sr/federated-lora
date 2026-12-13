"""Adapt Flower messages to the shared buffered scheduler."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from time import monotonic, sleep

from flwr.serverapp import Grid

from .adapters import Adapter
from .influence import BackgroundDiagnostics
from .flower_records import read_training_result, train_message
from .live import Arrival, LiveSettings, Pending, run_buffered
from .profiles import Profile
from .simulation import Evaluate, RunConfig, SaveFinal
from .telemetry import EventSink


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
    save_commit: SaveFinal | None = None,
    clock: Callable[[], float] = monotonic,
    pause: Callable[[float], None] = sleep,
    diagnostics: BackgroundDiagnostics | None = None,
    adaptive_svd: bool = False,
) -> Iterator[dict]:
    def dispatch(tasks: Sequence[Pending]) -> list[str]:
        return list(grid.push_messages([
            train_message(
                task.node, task.job, ttl=settings.reply_timeout,
                reply_delay=task.job.profile.delay_ticks * settings.reply_delay,
            )
            for task in tasks
        ]))

    def collect(pending: Mapping[str, Pending]) -> Iterator[Arrival]:
        for message in grid.pull_messages(tuple(pending)):
            message_id = message.metadata.reply_to_message_id
            task = pending.get(message_id)
            if task is None or message.metadata.src_node_id != task.node:
                continue
            if not message.has_content():
                reason = message.error.reason if message.has_error() else "reply has no content"
                yield Arrival(message_id, reason=reason)
                continue
            try:
                yield Arrival(message_id, read_training_result(message, task.job))
            except (KeyError, TypeError, ValueError) as error:
                yield Arrival(message_id, status="invalid", reason=str(error))

    yield from run_buffered(
        config, settings, nodes, initial, evaluate, dispatch=dispatch, collect=collect,
        measure=measure, emit=emit, save_final=save_final, save_commit=save_commit, clock=clock, pause=pause,
        diagnostics=diagnostics, adaptive_svd=adaptive_svd,
    )
