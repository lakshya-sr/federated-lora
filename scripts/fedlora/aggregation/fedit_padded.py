"""FedIT-style averaging across zero-padded rank slots."""

import numpy as np

from ..adapters import Adapter, Factors
from .types import Merge


def padded_factor_mean(clients: list[tuple[float, Adapter]], rank: int) -> Adapter:
    """Average factor slots, treating slots absent from a client as zero."""
    averaged = {}
    for name, layer in clients[0][1].items():
        a = np.zeros((rank, layer.a.shape[1]), dtype=np.float32)
        b = np.zeros((layer.b.shape[0], rank), dtype=np.float32)
        for weight, adapter in clients:
            factors = adapter[name]
            a[:factors.rank] += weight * factors.a
            b[:, :factors.rank] += weight * factors.b
        averaged[name] = Factors(a, b)
    return averaged


def aggregate(update: Merge) -> Adapter:
    return padded_factor_mean(update.weighted_clients(), update.config.global_rank)
