"""Register the aggregation methods supported by the training runners."""

from . import compact_svd, dense_svd, fedit, fedit_padded, ffa_lora, flexlora, flora
from .types import Merge, Method


METHODS = {
    "fedit": Method(fedit.aggregate, fixed_rank=True),
    "ffa-lora": Method(ffa_lora.aggregate, fixed_rank=True, shared_basis=True),
    "flora": Method(flora.aggregate, reset_local=True),
    "flexlora": Method(flexlora.aggregate),
    "fedit-padded": Method(fedit_padded.aggregate),
    "dense": Method(dense_svd.aggregate, synchronous=False),
    "compact": Method(compact_svd.aggregate, synchronous=False),
}
FEDERATED_METHODS = tuple(METHODS)
FLOWER_METHODS = (*FEDERATED_METHODS, "auto")
ROUND_METHODS = tuple(name for name, method in METHODS.items() if method.synchronous)
BUFFERED_METHODS = tuple(name for name, method in METHODS.items() if not method.synchronous)
FIXED_RANK_METHODS = tuple(name for name, method in METHODS.items() if method.fixed_rank)
