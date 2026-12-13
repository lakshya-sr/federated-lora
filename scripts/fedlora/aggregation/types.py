"""Inputs and metadata shared by the aggregation methods."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..adapters import Adapter

if TYPE_CHECKING:
    from ..simulation import Reply, RunConfig


@dataclass(frozen=True)
class Merge:
    current: Adapter
    version: int
    replies: Sequence[Reply]
    config: RunConfig
    policy_log: dict[int, dict[str, float]] | None = None
    adaptive_solvers: dict[str, int] | None = None

    def weighted_clients(self) -> list[tuple[float, Adapter]]:
        total = sum(reply.job.profile.examples for reply in self.replies)
        return [(reply.job.profile.examples / total, reply.trained) for reply in self.replies]


@dataclass(frozen=True)
class Method:
    aggregate: Callable[[Merge], Adapter]
    synchronous: bool = True
    fixed_rank: bool = False
    shared_basis: bool = False
    reset_local: bool = False
