"""Work package D: HVP power-iteration sharpness estimator and its dense reference."""

import time

import numpy as np
import pytest

from math_of_computing.landscapes.mlp import MlpLandscape
from math_of_computing.problems import _sharpness as S


def _matvec(matrix):
    return lambda q: matrix @ q


def _random_symmetric(seed, dim, spectrum):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(dim, dim)))
    return q @ np.diag(spectrum) @ q.T


@pytest.mark.parametrize(
    "spectrum",
    [
        [0.5, 1.0, 2.0, 7.0],  # positive definite
        [-9.0, -3.0, 0.5, 2.0],  # largest magnitude is negative: must return +2, not -9
        [-4.0, -2.0, -1.0, -0.5],  # negative definite: top algebraic is -0.5
        [1.0, 3.0, 3.0, 3.0],  # repeated top eigenvalue
    ],
)
def test_returns_largest_algebraic_eigenvalue(spectrum) -> None:
    matrix = _random_symmetric(1, len(spectrum), spectrum)
    estimate = S.top_eigenpair(_matvec(matrix), len(spectrum), seed=0, step=0)
    assert estimate.status == "converged"
    assert estimate.eigenvalue == pytest.approx(max(spectrum), rel=1e-9, abs=1e-12)
    q = estimate.eigenvector
    assert np.linalg.norm(q) == pytest.approx(1.0, rel=1e-12)
    residual = np.linalg.norm(matrix @ q - estimate.eigenvalue * q)
    assert residual == pytest.approx(estimate.residual, abs=1e-12)
    assert S.residual_accepted(estimate.eigenvalue, residual)


def test_estimator_is_deterministic_per_seed_and_step() -> None:
    matrix = _random_symmetric(2, 6, [0.1, 0.2, 0.3, 0.4, 0.5, 0.52])
    a = S.top_eigenpair(_matvec(matrix), 6, seed=3, step=50)
    b = S.top_eigenpair(_matvec(matrix), 6, seed=3, step=50)
    assert a.eigenvalue == b.eigenvalue and a.matvecs == b.matvecs
    np.testing.assert_array_equal(a.eigenvector, b.eigenvector)


def test_zero_operator_skips_normalization() -> None:
    estimate = S.top_eigenpair(_matvec(np.zeros((3, 3))), 3, seed=0, step=0)
    assert estimate.method == "zero-operator"
    assert estimate.eigenvalue == 0.0 and estimate.residual == 0.0
    assert np.all(np.isfinite(estimate.eigenvector))


def test_bad_start_on_saddle_yields_wrong_eigenpair_and_seeded_starts_fix_it() -> None:
    # PDF saddle Hessian [[0, -1], [-1, 0]]: (1, 1)/sqrt(2) is an exact eigenvector for -1,
    # so a lone start there converges with zero residual to the wrong (bottom) eigenvalue.
    saddle = np.array([[0.0, -1.0], [-1.0, 0.0]])
    lone = S.top_eigenpair(_matvec(saddle), 2, 0, 0, initial_vectors=[np.array([1.0, 1.0])])
    assert lone.eigenvalue == pytest.approx(-1.0) and lone.residual == pytest.approx(0.0)
    seeded = S.top_eigenpair(_matvec(saddle), 2, seed=0, step=0)
    assert seeded.eigenvalue == pytest.approx(1.0, rel=1e-9)


def test_block_fallback_resolves_close_top_eigenvalues() -> None:
    matrix = _random_symmetric(4, 8, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.999, 1.0])
    forced = S.top_eigenpair(_matvec(matrix), 8, seed=0, step=0, max_iter=1)
    assert forced.method == "block" and forced.status == "converged"
    assert forced.eigenvalue == pytest.approx(1.0, rel=1e-9)
    unresolved = S.top_eigenpair(_matvec(matrix), 8, 0, 0, max_iter=1, block_max_iter=1)
    assert unresolved.status == "unresolved" and unresolved.eigenvalue is None


def test_mlp_initialization_with_close_eigenvalues_uses_block_fallback() -> None:
    # Seed 0 at step 0: top two Hessian eigenvalues are about 0.3361 and 0.3392.
    landscape = MlpLandscape()
    params = landscape.initialize(0)
    estimate = S.top_eigenpair(S.hessian_operator(landscape, params), 8, seed=0, step=0)
    reference, _ = S.dense_top_eigenpair(landscape.hessian(params))
    assert estimate.method == "block"
    assert abs(estimate.eigenvalue - reference) <= 1e-5 * max(1.0, abs(reference))


def test_gd_trajectory_checkpoints_match_dense_reference_quickly() -> None:
    landscape = MlpLandscape()
    start = time.perf_counter()
    for seed in (1, 2):
        params = landscape.initialize(seed)
        for step in range(301):
            if step % 50 == 0:
                estimate = S.top_eigenpair(S.hessian_operator(landscape, params), 8, seed, step)
                reference, _ = S.dense_top_eigenpair(landscape.hessian(params))
                assert estimate.status == "converged"
                assert abs(estimate.eigenvalue - reference) <= 1e-5 * max(1.0, abs(reference))
            params = params - landscape.grad(params)
    assert time.perf_counter() - start < 5.0


def test_preconditioned_operator_matches_dense_and_is_similar_to_inverse_p_h() -> None:
    landscape = MlpLandscape()
    rng = np.random.default_rng(9)
    params = rng.normal(0.0, 0.5, 8)
    square_avg = rng.uniform(1e-4, 1.0, 8)
    epsilon = 1e-8
    dense = S.dense_preconditioned_matrix(landscape.hessian(params), square_avg, epsilon)
    operator = S.preconditioned_operator(landscape, params, square_avg, epsilon)
    for _ in range(3):
        q = rng.normal(size=8)
        np.testing.assert_allclose(operator(q), dense @ q, rtol=1e-12, atol=1e-13)
    # Independent check of the similarity claim: eig(D H D) == eig(P^{-1} H).
    p_inverse_h = landscape.hessian(params) / (np.sqrt(square_avg) + epsilon)[:, None]
    np.testing.assert_allclose(
        np.sort(np.linalg.eigvals(p_inverse_h).real), np.linalg.eigvalsh(dense), rtol=1e-9
    )
    estimate = S.top_eigenpair(operator, 8, seed=0, step=1)
    assert estimate.eigenvalue == pytest.approx(np.linalg.eigvalsh(dense)[-1], rel=1e-9)


def test_edge_ratio_and_acceptance_rule() -> None:
    assert S.edge_ratio(2.0, 1.0) == 1.0
    assert S.edge_ratio(150.0, 0.01) == pytest.approx(0.75)
    assert S.residual_accepted(1000.0, 9e-4)
    assert not S.residual_accepted(0.5, 2e-6)


def test_invalid_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="shape"):
        S.top_eigenpair(lambda q: np.ones(3), 2, 0, 0)
    with pytest.raises(ValueError):
        S.top_eigenpair(lambda q: q, 0, 0, 0)
    with pytest.raises(ValueError):
        S.top_eigenpair(lambda q: q, 2, 0, 0, initial_vectors=[np.zeros(2)])
    with pytest.raises(ValueError, match="symmetric"):
        S.dense_top_eigenpair(np.array([[0.0, 1.0], [0.0, 0.0]]))
    with pytest.raises(ValueError, match="nonnegative"):
        S.preconditioner_scaling(np.array([-1.0]), 1e-8)
    with pytest.raises(ValueError, match="epsilon"):
        S.preconditioner_scaling(np.array([1.0]), 0.0)
