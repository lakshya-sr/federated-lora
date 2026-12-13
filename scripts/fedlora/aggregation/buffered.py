"""Delta weighting shared by both buffered SVD methods."""

from ..adapters import Adapter, refactor, stack, update_norm
from .types import Merge


def aggregate_deltas(update: Merge, *, compact: bool) -> Adapter:
    current, version, replies, config = update.current, update.version, update.replies, update.config
    policy_log = update.policy_log
    counts = [reply.job.profile.examples for reply in replies]
    if config.example_cap:
        counts = [min(count, config.example_cap) for count in counts]
    total = sum(counts)
    weighted_deltas = []
    for count, reply in zip(counts, replies):
        delta = {
            name: stack([(1.0, reply.trained[name]), (-1.0, dispatched)])
            for name, dispatched in reply.job.initial.items()
        }
        base_weight = count / total
        discount = (1 + version - reply.job.version) ** -config.staleness_power
        norm = update_norm(delta) if config.clip_norm or policy_log is not None else 0.0
        clip_factor = config.clip_norm / norm if 0 < config.clip_norm < norm else 1.0
        weight = base_weight * discount * clip_factor
        if policy_log is not None:
            policy_log[reply.job.profile.client_id] = {
                "base_weight": base_weight,
                "staleness_factor": discount,
                "clip_factor": clip_factor,
                "update_norm": norm,
                "effective_weight": weight,
            }
        weighted_deltas.append((weight, delta))

    return {
        name: refactor(
            stack([(1.0, factors)] + [(weight, delta[name]) for weight, delta in weighted_deltas]),
            config.global_rank,
            compact=compact,
            dense_when_full_core=config.dense_when_full_core,
            adaptive_solvers=update.adaptive_solvers,
        )
        for name, factors in current.items()
    }
