"""FFA-LoRA aggregation with a shared, frozen A basis."""

from ..adapters import Adapter, Factors
from .types import Merge


def aggregate(update: Merge) -> Adapter:
    clients = update.weighted_clients()
    return {
        name: Factors(factors.a, sum(weight * adapter[name].b for weight, adapter in clients))
        for name, factors in update.current.items()
    }
