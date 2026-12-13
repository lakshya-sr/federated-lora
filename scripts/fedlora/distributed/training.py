"""Reconstruct a local training job from its method and transported factors."""

from collections.abc import Callable

from ..adapters import Adapter, a_digest
from ..aggregation import METHODS
from ..aggregation.flora import fresh_adapter
from ..backends import Backend
from ..profiles import Profile
from ..simulation import Job


class ClientStopped(Exception):
    """A local control requested that the worker leave."""


def local_job(
    backend: Backend,
    profile: Profile,
    tick: int,
    version: int,
    method: str,
    seed: int,
    *,
    decode: Callable[[Adapter | None], Adapter],
    backbone: Adapter | None = None,
    shared_digest: str | None = None,
) -> Job:
    rule = METHODS[method]
    if rule.reset_local:
        template = backbone if backbone is not None else backend.initial_adapter(profile.rank)
        initial = fresh_adapter(template, profile.rank, seed, tick, profile.client_id)
    else:
        basis = backend.initial_adapter(profile.rank) if rule.shared_basis else None
        if basis is not None and a_digest(basis) != shared_digest:
            raise ValueError("the local FFA-LoRA basis differs from the server basis")
        initial = decode(basis)
    return Job(profile, tick, version, initial, method, backbone)
