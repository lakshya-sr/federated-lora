"""Operations on effective LoRA weights, represented as B @ A."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Factors:
    a: NDArray[np.float32]
    b: NDArray[np.float32]

    @property
    def rank(self) -> int:
        return self.a.shape[0]


Adapter = dict[str, Factors]


def a_digest(adapter: Adapter) -> str:
    digest = sha256()
    for name, pair in sorted(adapter.items()):
        digest.update(name.encode("utf-8"))
        digest.update(pair.a.astype("<f4", copy=False).tobytes())
    return digest.hexdigest()


def payload_bytes(adapter: Adapter) -> int:
    return sum(factors.a.nbytes + factors.b.nbytes for factors in adapter.values())


def project(adapter: Adapter, rank: int) -> Adapter:
    """Take a prefix of the server's ordered factors for client warm starts."""
    return {
        name: Factors(factors.a[:rank].copy(), factors.b[:, :rank].copy())
        for name, factors in adapter.items()
    }


def stack(terms: list[tuple[float, Factors]]) -> Factors:
    return Factors(
        np.concatenate([factors.a for _, factors in terms], axis=0),
        np.concatenate([weight * factors.b for weight, factors in terms], axis=1),
    )


def _qr_core(
    factors: Factors,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    left, left_r = np.linalg.qr(factors.b.astype(np.float64), mode="reduced")
    right, right_r = np.linalg.qr(factors.a.T.astype(np.float64), mode="reduced")
    return left, left_r @ right_r.T, right


def update_norm(adapter: Adapter) -> float:
    """Evaluate the Frobenius norm across layers in the reduced QR spaces."""
    return float(np.sqrt(sum(np.sum(_qr_core(factors)[1] ** 2) for factors in adapter.values())))


def factorize_dense(dense: NDArray[np.float64], rank: int) -> Factors:
    u, singular, vt = np.linalg.svd(dense, full_matrices=False)
    # Keep A nonzero even along zero singular directions so clients can train B.
    return Factors(vt[:rank].astype(np.float32), (u[:, :rank] * singular[:rank]).astype(np.float32))


def refactor(
    factors: Factors, rank: int, *, compact: bool, dense_when_full_core: bool = False,
    adaptive_solvers: dict[str, int] | None = None,
) -> Factors:
    outputs, inputs = factors.b.shape[0], factors.a.shape[1]
    if adaptive_solvers is not None:
        # Near the full rank the QR work can outweigh the savings from a smaller SVD.
        compact = compact and 3 * factors.rank < 2 * min(outputs, inputs)
        solver = "compact" if compact else "dense"
        adaptive_solvers[solver] = adaptive_solvers.get(solver, 0) + 1
    elif dense_when_full_core and factors.rank >= max(outputs, inputs):
        compact = False
    if not compact:
        return factorize_dense(factors.b.astype(np.float64) @ factors.a.astype(np.float64), rank)
    left, core, right = _qr_core(factors)
    u, singular, vt = np.linalg.svd(core, full_matrices=False)
    u, vt = left @ u[:, :rank], vt[:rank] @ right.T
    return Factors(vt.astype(np.float32), (u * singular[:rank]).astype(np.float32))


def check_adapter(adapter: Adapter, reference: Adapter) -> None:
    if adapter.keys() != reference.keys():
        raise ValueError("adapter layers do not match the request")
    for name, factors in adapter.items():
        expected = reference[name]
        if factors.a.shape != expected.a.shape or factors.b.shape != expected.b.shape:
            raise ValueError(f"unexpected adapter shape for {name}")
        if not np.isfinite(factors.a).all() or not np.isfinite(factors.b).all():
            raise ValueError(f"non-finite adapter for {name}")
