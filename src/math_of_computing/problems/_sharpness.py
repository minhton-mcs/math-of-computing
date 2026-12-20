"""Sharpness estimation shared by Work package D's edge-of-stability problems.

Not a problem module: the leading underscore keeps it out of discovery.

Operators
---------
A symmetric linear operator is given as a matrix-vector product ``matvec(q)``.

* GD sharpness uses the Hessian, ``q -> H q`` (``hessian_operator``).
* RMSProp sharpness uses the preconditioned Hessian. RMSProp's step is
  ``x - eta P^{-1} g`` with ``P = diag(sqrt(v) + epsilon)``, so its local
  linearization is governed by ``P^{-1} H``. That matrix is not symmetric, but
  it is similar to ``D H D`` with ``D = P^{-1/2}``, which is. Both have the same
  eigenvalues, so ``preconditioned_operator`` applies ``q -> D H D q``. ``v`` is
  the second-moment average used in the most recent RMSProp update.

Estimator (``top_eigenpair``)
-----------------------------
Finds the largest *algebraic* eigenvalue, not the largest in magnitude:

1. Shift ``s = sqrt(sum_j ||A e_j||^2) = ||A||_F >= ||A||_2`` so every
   eigenvalue of ``A + s I`` is non-negative and the largest algebraic
   eigenvalue of ``A`` becomes the dominant one. ``s = 0`` means ``A = 0``:
   return eigenvalue 0 without normalizing a zero vector.
2. Power iteration on ``A + s I`` from three unit starts seeded by
   ``default_rng([seed, step, restart])``, restarts 0-2, at most ``max_iter``
   iterations each. A start is accepted when its Rayleigh quotient
   ``lambda = q^T A q`` satisfies ``||A q - lambda q|| <= tol max(1, |lambda|)``.
   A zero product ends that start.
3. Keep the largest accepted ``lambda``. A small residual alone only proves an
   eigenpair, not the top one; several starts guard against a start orthogonal
   to the top eigenvector.
4. If no start is accepted, run block iteration (restart 3) with
   ``min(4, n)`` orthonormal columns: apply ``A + s I``, orthonormalize by QR,
   lift the top Ritz vector of ``Q^T A Q`` and test the same residual. Report
   ``unresolved`` after ``block_max_iter`` iterations.

Independent reference (``dense_top_eigenpair``) uses ``numpy.linalg.eigh`` on
an explicitly assembled matrix and never calls ``matvec``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Any, Literal

import numpy as np

from math_of_computing.core import FloatArray, validated_vector

MatVec = Callable[[FloatArray], FloatArray]
EstimateStatus = Literal["converged", "unresolved"]
EstimateMethod = Literal["zero-operator", "power", "block", "none"]

DEFAULT_TOLERANCE = 1e-6
DEFAULT_MAX_ITER = 2000
DEFAULT_RESTARTS = 3
DEFAULT_BLOCK_SIZE = 4
DEFAULT_BLOCK_MAX_ITER = 250


@dataclass(frozen=True)
class EigenEstimate:
    """Result of ``top_eigenpair``; numeric fields are ``None`` when unresolved."""

    status: EstimateStatus
    eigenvalue: float | None
    eigenvector: FloatArray | None
    residual: float | None
    method: EstimateMethod
    restart: int | None
    matvecs: int
    shift: float


# ----------------------------------------------------------------- operators
def hessian_operator(landscape: Any, params: FloatArray) -> MatVec:
    """``q -> H(params) q`` through the landscape's handwritten HVP."""
    params = validated_vector(params)
    return lambda vector: landscape.hvp(params, vector)


def preconditioner_scaling(square_avg: FloatArray, epsilon: float) -> FloatArray:
    """``D = diag(P)^{-1/2}`` with ``P = sqrt(square_avg) + epsilon``, as a vector."""
    v = validated_vector(square_avg, name="square_avg")
    if np.any(v < 0.0):
        raise ValueError("square_avg must be nonnegative")
    if isinstance(epsilon, bool) or not math.isfinite(float(epsilon)) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    return 1.0 / np.sqrt(np.sqrt(v) + float(epsilon))


def preconditioned_operator(
    landscape: Any, params: FloatArray, square_avg: FloatArray, epsilon: float
) -> MatVec:
    """``q -> D H D q``, symmetric and similar to RMSProp's ``P^{-1} H``."""
    params = validated_vector(params)
    scaling = preconditioner_scaling(square_avg, epsilon)
    if scaling.shape != params.shape:
        raise ValueError("square_avg shape must match params")
    return lambda vector: scaling * landscape.hvp(params, scaling * vector)


def dense_preconditioned_matrix(
    hessian: Any, square_avg: FloatArray, epsilon: float
) -> FloatArray:
    """Explicit ``D H D`` for the independent reference."""
    matrix = _validated_square(hessian)
    scaling = preconditioner_scaling(square_avg, epsilon)
    if scaling.shape != (matrix.shape[0],):
        raise ValueError("square_avg shape must match the Hessian")
    return scaling[:, None] * matrix * scaling[None, :]


# ---------------------------------------------------------------- reference
def dense_top_eigenpair(matrix: Any) -> tuple[float, FloatArray]:
    """Largest algebraic eigenvalue and a unit eigenvector by ``numpy.linalg.eigh``."""
    symmetric = _validated_square(matrix)
    scale = max(1.0, float(np.abs(symmetric).max()))
    if not np.allclose(symmetric, symmetric.T, rtol=0.0, atol=1e-12 * scale):
        raise ValueError("matrix must be symmetric")
    values, vectors = np.linalg.eigh(0.5 * (symmetric + symmetric.T))
    return float(values[-1]), vectors[:, -1].copy()


def edge_ratio(eigenvalue: float, learning_rate: float) -> float:
    """``eta * lambda_max / 2``; equals 1 exactly at the stability threshold ``2/eta``."""
    return float(learning_rate) * float(eigenvalue) / 2.0


def residual_accepted(eigenvalue: float, residual: float, tol: float = DEFAULT_TOLERANCE) -> bool:
    """The shared eigenpair acceptance rule ``||A q - lambda q|| <= tol max(1, |lambda|)``."""
    return bool(residual <= tol * max(1.0, abs(eigenvalue)))


# ---------------------------------------------------------------- estimator
def top_eigenpair(
    matvec: MatVec,
    dim: int,
    seed: int,
    step: int,
    *,
    tol: float = DEFAULT_TOLERANCE,
    max_iter: int = DEFAULT_MAX_ITER,
    restarts: int = DEFAULT_RESTARTS,
    block_size: int = DEFAULT_BLOCK_SIZE,
    block_max_iter: int = DEFAULT_BLOCK_MAX_ITER,
    initial_vectors: Sequence[FloatArray] | None = None,
) -> EigenEstimate:
    """Largest algebraic eigenpair of a symmetric operator; see the module docstring.

    ``initial_vectors`` replaces the seeded scalar starts; it exists so tests and
    adversarial cases can reproduce a specific (possibly bad) start.
    """
    if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)) or dim < 1:
        raise ValueError("dim must be a positive integer")
    if not math.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    counter = _CountingOperator(matvec, int(dim))

    columns = [counter(unit) for unit in np.eye(dim)]
    shift = math.sqrt(sum(float(column @ column) for column in columns))
    if shift == 0.0:
        start = _unit_starts(dim, seed, step, 1, initial_vectors)[0]
        return EigenEstimate("converged", 0.0, start, 0.0, "zero-operator", 0, counter.calls, 0.0)

    best: EigenEstimate | None = None
    for restart, q in enumerate(_unit_starts(dim, seed, step, restarts, initial_vectors)):
        for _ in range(max_iter):
            product = counter(q)
            eigenvalue = float(q @ product)
            residual = float(np.linalg.norm(product - eigenvalue * q))
            if residual_accepted(eigenvalue, residual, tol):
                if best is None or eigenvalue > best.eigenvalue:  # type: ignore[operator]
                    best = EigenEstimate(
                        "converged", eigenvalue, q.copy(), residual, "power", restart,
                        0, shift,
                    )
                break
            shifted = product + shift * q
            norm = float(np.linalg.norm(shifted))
            if norm == 0.0:
                break
            q = shifted / norm
    if best is not None:
        return _with_matvecs(best, counter.calls)

    k = min(block_size, dim)
    rng = np.random.default_rng([int(seed), int(step), restarts])
    basis, _ = np.linalg.qr(rng.standard_normal((dim, k)))
    for _ in range(block_max_iter):
        images = np.column_stack([counter(basis[:, c]) for c in range(k)])
        projected = basis.T @ images
        _, ritz = np.linalg.eigh(0.5 * (projected + projected.T))
        q = basis @ ritz[:, -1]
        q_norm = float(np.linalg.norm(q))
        product = (images @ ritz[:, -1]) / q_norm  # A q by linearity, no extra matvec
        q = q / q_norm
        eigenvalue = float(q @ product)
        residual = float(np.linalg.norm(product - eigenvalue * q))
        if residual_accepted(eigenvalue, residual, tol):
            return EigenEstimate(
                "converged", eigenvalue, q, residual, "block", restarts, counter.calls, shift
            )
        basis, _ = np.linalg.qr(images + shift * basis)
    return EigenEstimate("unresolved", None, None, None, "none", None, counter.calls, shift)


# ------------------------------------------------------------------ helpers
class _CountingOperator:
    def __init__(self, matvec: MatVec, dim: int) -> None:
        self._matvec = matvec
        self._dim = dim
        self.calls = 0

    def __call__(self, vector: FloatArray) -> FloatArray:
        self.calls += 1
        product = validated_vector(self._matvec(np.array(vector, dtype=np.float64)), name="matvec output")
        if product.shape != (self._dim,):
            raise ValueError(f"matvec output must have shape ({self._dim},)")
        return product


def _unit_starts(
    dim: int, seed: int, step: int, count: int, initial_vectors: Sequence[FloatArray] | None
) -> list[FloatArray]:
    if initial_vectors is not None:
        starts = [validated_vector(vector, name="initial vector") for vector in initial_vectors]
    else:
        starts = [
            np.random.default_rng([int(seed), int(step), restart]).standard_normal(dim)
            for restart in range(count)
        ]
    units = []
    for start in starts:
        norm = float(np.linalg.norm(start))
        if start.shape != (dim,) or norm == 0.0:
            raise ValueError("initial vectors must be nonzero with the operator dimension")
        units.append(start / norm)
    return units


def _with_matvecs(estimate: EigenEstimate, matvecs: int) -> EigenEstimate:
    return EigenEstimate(
        estimate.status, estimate.eigenvalue, estimate.eigenvector, estimate.residual,
        estimate.method, estimate.restart, matvecs, estimate.shift,
    )


def _validated_square(matrix: Any) -> FloatArray:
    array = np.asarray(matrix)
    if array.dtype != np.float64 or array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError("matrix must be a square float64 array")
    if array.shape[0] < 1 or not np.all(np.isfinite(array)):
        raise ValueError("matrix must be non-empty and finite")
    return array
