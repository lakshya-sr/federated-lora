"""Client influence in effective model-weight space."""

from collections import deque
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

from .adapters import Adapter, stack, update_norm
from .telemetry import EventSink


def adapter_distance(left: Adapter, right: Adapter) -> float:
    """Frobenius distance across adapted layers without forming dense updates."""
    return update_norm({
        name: stack([(1.0, pair), (-1.0, right[name])])
        for name, pair in left.items()
    })


def gini(values: Sequence[float]) -> float:
    ordered = sorted(values)
    total = sum(ordered)
    if total == 0:
        return 0.0
    count = len(ordered)
    return sum((2 * index + 1 - count) * value for index, value in enumerate(ordered)) / (count * total)


@dataclass
class CommitMeasurement:
    aggregation_seconds: float = 0.0
    leave_one_out: dict[int, float] = field(default_factory=dict)
    deferred: Callable[[], dict[int, float]] | None = None

    def published_record(self, totals: dict[int, float]) -> dict:
        if self.deferred is not None:
            return {"aggregation_seconds": self.aggregation_seconds}
        return self.record(totals)

    def record(self, totals: dict[int, float]) -> dict:
        for client, influence in self.leave_one_out.items():
            totals[client] += influence
        return {
            "aggregation_seconds": self.aggregation_seconds,
            "leave_one_out_influence": self.leave_one_out,
            "cumulative_influence": totals.copy(),
            "influence_gini": gini(list(totals.values())),
        }


class BackgroundDiagnostics:
    def __init__(self, emit: EventSink, client_ids: Iterable[int]):
        self._emit = emit
        self._totals = dict.fromkeys(client_ids, 0.0)
        self._influence_pool = ThreadPoolExecutor(max_workers=1)
        self._preview_pool = ThreadPoolExecutor(max_workers=1)
        self._influence: deque[Future[None]] = deque()
        self._preview: Future[None] | None = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._preview_pool.shutdown(cancel_futures=True)
        self._influence_pool.shutdown(cancel_futures=True)

    def _record_influence(self, version: int, measurement: CommitMeasurement) -> None:
        assert measurement.deferred is not None
        measurement.leave_one_out = measurement.deferred()
        self._emit({"event": "influence", "version": version, **measurement.record(self._totals)})

    def measure(self, version: int, measurement: CommitMeasurement) -> None:
        # Keep exact, ordered measurements with at most one running and one queued.
        if len(self._influence) == 2:
            self._influence.popleft().result()
        self._influence.append(self._influence_pool.submit(self._record_influence, version, measurement))

    def report_evaluation(self, version: int, evaluate: Callable[[Adapter], dict], adapter: Adapter) -> None:
        self._emit({"event": "validation", "version": version, **evaluate(adapter)})

    def preview(self, version: int, evaluate: Callable[[Adapter], dict], adapter: Adapter) -> None:
        if self._preview is not None:
            if not self._preview.done():
                return
            self._preview.result()
        self._preview = self._preview_pool.submit(self.report_evaluation, version, evaluate, adapter)

    def finish_previews(self) -> None:
        if self._preview is not None:
            self._preview.result()
            self._preview = None

    def finish(self) -> None:
        self.finish_previews()
        while self._influence:
            self._influence.popleft().result()
