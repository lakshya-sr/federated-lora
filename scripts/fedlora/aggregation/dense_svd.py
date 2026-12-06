"""Full-matrix SVD aggregation for versioned LoRA deltas."""

from ..adapters import Adapter
from .buffered import aggregate_deltas
from .types import Merge


def aggregate(update: Merge) -> Adapter:
    return aggregate_deltas(update, compact=False)
