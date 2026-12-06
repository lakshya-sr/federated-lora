"""FlexLoRA weighted dense updates and rank projection."""

import numpy as np

from ..adapters import Adapter, factorize_dense
from .types import Merge


def flexlora(clients: list[tuple[float, Adapter]], rank: int) -> Adapter:
    aggregate = {}
    for name, template in clients[0][1].items():
        dense = np.zeros((template.b.shape[0], template.a.shape[1]), dtype=np.float64)
        for weight, adapter in clients:
            layer = adapter[name]
            dense += weight * (layer.b.astype(np.float64) @ layer.a.astype(np.float64))
        aggregate[name] = factorize_dense(dense, rank)
    return aggregate


def aggregate(update: Merge) -> Adapter:
    return flexlora(update.weighted_clients(), update.config.global_rank)
