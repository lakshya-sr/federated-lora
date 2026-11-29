"""Five device profiles and reproducible network events."""

from dataclasses import dataclass

import numpy as np


OUTAGE_PATTERNS = ("none", "random", "bursty", "correlated")
DEFAULT_EXAMPLE_COUNTS = (50, 25, 15, 7, 3)


@dataclass(frozen=True)
class Profile:
    client_id: int
    rank: int
    steps: int
    examples: int
    delay_ticks: int


def device_profiles(
    *, fixed_rank: int | None = None, counts: tuple[int, ...] = DEFAULT_EXAMPLE_COUNTS
) -> tuple[Profile, ...]:
    if len(counts) != 5 or min(counts) < 1:
        raise ValueError("expected five positive training example counts")
    return tuple(
        Profile(client, fixed_rank or rank, steps, examples, delay)
        for client, (rank, steps, examples, delay) in enumerate(
            zip((16, 8, 8, 4, 2), (8, 4, 4, 2, 1), counts, (0, 0, 1, 1, 2), strict=True)
        )
    )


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
