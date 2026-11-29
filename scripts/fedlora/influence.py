"""Client influence in effective model-weight space."""

from collections.abc import Sequence
from dataclasses import dataclass, field

from .adapters import Adapter, stack, update_norm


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

    def record(self, totals: dict[int, float]) -> dict:
        for client, influence in self.leave_one_out.items():
            totals[client] += influence
        return {
            "aggregation_seconds": self.aggregation_seconds,
            "leave_one_out_influence": self.leave_one_out,
            "cumulative_influence": totals.copy(),
            "influence_gini": gini(list(totals.values())),
        }
