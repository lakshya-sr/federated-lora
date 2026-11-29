"""Round-based LoRA aggregation and initialization rules."""

import numpy as np

from .adapters import Adapter, Factors, factorize_dense, stack


FIXED_RANK_METHODS = ("fedit", "ffa-lora")
ROUND_METHODS = (*FIXED_RANK_METHODS, "flora", "flexlora")
BUFFERED_METHODS = ("dense", "compact")
FEDERATED_METHODS = (*ROUND_METHODS, *BUFFERED_METHODS)


def fresh_adapter(template: Adapter, rank: int, seed: int, tick: int, client: int) -> Adapter:
    rng = np.random.default_rng([seed, tick, client])
    fresh = {}
    for name in sorted(template):
        factors = template[name]
        inputs = factors.a.shape[1]
        outputs = factors.b.shape[0]
        bound = inputs ** -0.5
        fresh[name] = Factors(
            rng.uniform(-bound, bound, (rank, inputs)).astype(np.float32),
            np.zeros((outputs, rank), dtype=np.float32),
        )
    return fresh


def _bounded_stack(factors: Factors) -> Factors:
    outputs, inputs = factors.b.shape[0], factors.a.shape[1]
    if factors.rank <= min(outputs, inputs):
        return factors
    # Folding the accumulated update into a matrix and identity retains every direction.
    dense = (factors.b.astype(np.float64) @ factors.a.astype(np.float64)).astype(np.float32)
    if inputs <= outputs:
        return Factors(np.eye(inputs, dtype=np.float32), dense)
    return Factors(dense, np.eye(outputs, dtype=np.float32))


def stack_flora(previous: Adapter | None, clients: list[tuple[float, Adapter]]) -> Adapter:
    accumulated = {}
    for name in clients[0][1]:
        parts = [(weight, adapter[name]) for weight, adapter in clients]
        if previous is not None:
            parts.insert(0, (1.0, previous[name]))
        accumulated[name] = _bounded_stack(stack(parts))
    return accumulated


def flexlora(clients: list[tuple[float, Adapter]], rank: int) -> Adapter:
    aggregate = {}
    for name, template in clients[0][1].items():
        dense = np.zeros((template.b.shape[0], template.a.shape[1]), dtype=np.float64)
        for weight, adapter in clients:
            layer = adapter[name]
            dense += weight * (layer.b.astype(np.float64) @ layer.a.astype(np.float64))
        aggregate[name] = factorize_dense(dense, rank)
    return aggregate
