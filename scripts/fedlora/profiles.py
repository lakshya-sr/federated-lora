"""Five device profiles and reproducible network events."""

from collections.abc import Iterable
from dataclasses import dataclass, replace
from itertools import cycle

import numpy as np


OUTAGE_PATTERNS = ("none", "random", "bursty", "correlated")
DEFAULT_EXAMPLE_COUNTS = (50, 25, 15, 7, 3)
CLIENT_PRECISIONS = ("fp32", "fp16", "nf4")
PRECISION_PROFILES = ("fp32", "fp16", "mixed")


@dataclass(frozen=True)
class Profile:
    client_id: int
    rank: int
    steps: int
    examples: int
    delay_ticks: int
    precision: str = "fp32"

    def __post_init__(self) -> None:
        if self.precision not in CLIENT_PRECISIONS:
            raise ValueError(f"unknown client precision: {self.precision}")


def device_profiles(
    *,
    fixed_rank: int | None = None,
    counts: tuple[int, ...] = DEFAULT_EXAMPLE_COUNTS,
    precision_profile: str = "fp32",
) -> tuple[Profile, ...]:
    if not counts or min(counts) < 1:
        raise ValueError("expected positive training example counts for at least one device")
    if precision_profile not in PRECISION_PROFILES:
        raise ValueError(f"unknown precision profile: {precision_profile}")
    precisions = ("fp16", "fp16", "fp16", "nf4", "nf4") if precision_profile == "mixed" else (precision_profile,)
    templates = ((16, 8, 0), (8, 4, 0), (8, 4, 1), (4, 2, 1), (2, 1, 2))
    return tuple(
        Profile(client, fixed_rank or rank, steps, examples, delay, precision)
        for client, (examples, (rank, steps, delay), precision) in enumerate(
            zip(counts, cycle(templates), cycle(precisions))
        )
    )


def configure_devices(
    profiles: tuple[Profile, ...],
    ranks: str = "",
    steps: str = "",
    delays: str = "",
    *,
    fixed_rank: int | None = None,
) -> tuple[Profile, ...]:
    """Apply optional five-value overrides from Flower's scalar configuration."""
    values = []
    for spec, field, allowed in (
        (ranks, "rank", {fixed_rank} if fixed_rank else {2, 4, 8, 16}),
        (steps, "steps", range(1, 65)),
        (delays, "delay_ticks", range(9)),
    ):
        picked = tuple(map(int, spec.split(","))) if spec else tuple(getattr(p, field) for p in profiles)
        if len(picked) != len(profiles) or any(value not in allowed for value in picked):
            raise ValueError(f"invalid {field} override for {len(profiles)} devices")
        values.append(picked)
    return tuple(
        replace(profile, rank=rank, steps=local_steps, delay_ticks=delay)
        for profile, rank, local_steps, delay in zip(profiles, *values, strict=True)
    )


def precision_metadata(profiles: Iterable[Profile]) -> dict[str, dict[str, str]]:
    return {"client_precision": {str(profile.client_id): profile.precision for profile in profiles}}


def lost_uploads(
    profiles: tuple[Profile, ...], ticks: int, pattern: str, rate: float, seed: int
) -> set[tuple[int, int]]:
    if pattern not in OUTAGE_PATTERNS or not 0 <= rate <= 1 or ticks < 1:
        raise ValueError("invalid outage pattern, rate or tick count")
    if pattern == "none":
        return set()

    rng = np.random.default_rng(seed)
    slots = [(tick, profile.client_id) for tick in range(ticks) for profile in profiles]
    count = round(len(slots) * rate)
    if pattern == "bursty":
        lost = set()
        while len(lost) < count:
            remaining = count - len(lost)
            for length in range(min(3, ticks, remaining), 0, -1):
                bursts = [
                    [(tick, profile.client_id) for tick in range(start, start + length)]
                    for profile in profiles
                    for start in range(ticks - length + 1)
                ]
                available = [burst for burst in bursts if lost.isdisjoint(burst)]
                if available:
                    lost.update(available[rng.integers(len(available))])
                    break
        return lost

    probability = None
    if pattern == "correlated":
        weights = np.array([1 + profile.delay_ticks for profile in profiles], dtype=np.float64)
        probability = np.tile(weights, ticks)
        probability /= probability.sum()
    picked = rng.choice(len(slots), count, replace=False, p=probability)
    return {slots[index] for index in picked}
