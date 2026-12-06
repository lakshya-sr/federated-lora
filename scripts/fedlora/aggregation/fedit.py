"""FedIT-style weighted averaging of the two LoRA factors."""

from ..adapters import Adapter, Factors
from .types import Merge


def aggregate(update: Merge) -> Adapter:
    clients = update.weighted_clients()
    return {
        name: Factors(
            sum(weight * adapter[name].a for weight, adapter in clients),
            sum(weight * adapter[name].b for weight, adapter in clients),
        )
        for name in update.current
    }
