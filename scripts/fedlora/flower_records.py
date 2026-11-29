"""Serialize only adapter factors and the metadata needed for a training task."""

from flwr.app import Array, ArrayRecord

from .adapters import Adapter, Factors


def encode_adapter(adapter: Adapter) -> ArrayRecord:
    return ArrayRecord({
        f"{name}:{factor}": Array.from_numpy_ndarray(value)
        for name, pair in adapter.items()
        for factor, value in (("a", pair.a), ("b", pair.b))
    })


def decode_adapter(record: ArrayRecord) -> Adapter:
    pairs = {}
    for key, value in record.items():
        name, factor = key.rsplit(":", 1)
        pairs.setdefault(name, {})[factor] = value.numpy()
    return {
        name: Factors(pair["a"].astype("float32"), pair["b"].astype("float32"))
        for name, pair in pairs.items()
    }
