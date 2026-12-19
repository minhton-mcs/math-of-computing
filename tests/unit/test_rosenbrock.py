"""Work package E: Rosenbrock landscape values, derivatives, and contract."""

import numpy as np
import pytest

from math_of_computing.core import HvpLandscape, Landscape
from math_of_computing.landscapes import get_landscape
from math_of_computing.landscapes.rosenbrock import RosenbrockLandscape
from math_of_computing.verification import check_gradient


def test_registered_with_hvp_capability() -> None:
    landscape = get_landscape("rosenbrock")
    assert isinstance(landscape, RosenbrockLandscape)
    assert isinstance(landscape, Landscape)
    assert isinstance(landscape, HvpLandscape)


def test_known_values_two_dimensional() -> None:
    landscape = RosenbrockLandscape()
    # f(-1.2, 1) = 100 (1 - 1.44)^2 + (2.2)^2 = 19.36 + 4.84 = 24.2
    assert landscape.loss(np.array([-1.2, 1.0])) == pytest.approx(24.2)
    # grad = (-400 x (y - x^2) - 2 (1 - x), 200 (y - x^2))
    np.testing.assert_allclose(
        landscape.grad(np.array([-1.2, 1.0])), [-215.6, -88.0], rtol=1e-12
    )
    assert landscape.loss(np.zeros(2)) == pytest.approx(1.0)


@pytest.mark.parametrize("dim", [2, 3, 7])
def test_minimizer_is_stationary_with_zero_loss(dim) -> None:
    landscape = RosenbrockLandscape(dim=dim)
    x_star = landscape.minimizer
    assert landscape.loss(x_star) == 0.0
    np.testing.assert_array_equal(landscape.grad(x_star), np.zeros(dim))
    assert np.all(np.linalg.eigvalsh(landscape.hessian(x_star)) > 0)


def test_general_a_two_dimensional_minimizer() -> None:
    landscape = RosenbrockLandscape(a=2.0, b=5.0)
    np.testing.assert_array_equal(landscape.minimizer, [2.0, 4.0])
    assert landscape.loss(landscape.minimizer) == 0.0
    with pytest.raises(ValueError):
        RosenbrockLandscape(dim=3, a=2.0).minimizer


def test_initialize_is_seeded_float64_and_dimensioned() -> None:
    landscape = RosenbrockLandscape(dim=5)
    a, b = landscape.initialize(3), landscape.initialize(3)
    np.testing.assert_array_equal(a, b)
    assert a.dtype == np.float64 and a.shape == (5,)
    assert not np.array_equal(a, landscape.initialize(4))
    exact = RosenbrockLandscape(init_scale=0.0).initialize(0)
    np.testing.assert_array_equal(exact, [-1.2, 1.0])


@pytest.mark.parametrize("dim", [2, 3, 6])
def test_gradient_matches_central_differences(dim) -> None:
    landscape = RosenbrockLandscape(dim=dim)
    for case in landscape.gradient_check_cases():
        error = check_gradient(
            landscape.loss, landscape.grad, case.params, case.context, case.step_size
        )
        assert error.passed, (case.case_id, error)


@pytest.mark.parametrize("dim", [2, 4])
def test_hessian_and_hvp_match_finite_differences_of_gradient(dim) -> None:
    landscape = RosenbrockLandscape(dim=dim)
    rng = np.random.default_rng(0)
    h = 1e-6
    for _ in range(5):
        x = rng.uniform(-2.0, 2.0, dim)
        numeric = np.empty((dim, dim))
        for j in range(dim):
            e = np.zeros(dim)
            e[j] = h
            numeric[:, j] = (landscape.grad(x + e) - landscape.grad(x - e)) / (2 * h)
        hessian = landscape.hessian(x)
        np.testing.assert_allclose(hessian, hessian.T, rtol=0, atol=0)
        np.testing.assert_allclose(hessian, numeric, rtol=1e-6, atol=1e-6)
        v = rng.standard_normal(dim)
        np.testing.assert_allclose(landscape.hvp(x, v), hessian @ v, rtol=1e-12, atol=1e-10)


def test_stochastic_context_is_additive_unbiased_noise() -> None:
    landscape = RosenbrockLandscape(dim=3)
    x = np.array([0.3, -0.4, 1.1])
    xi = np.array([0.5, -1.0, 2.0])
    assert landscape.loss(x, xi) == pytest.approx(landscape.loss(x) + xi @ x)
    np.testing.assert_allclose(landscape.grad(x, xi), landscape.grad(x) + xi)
    np.testing.assert_array_equal(landscape.hessian(x, xi), landscape.hessian(x))


def test_inputs_are_not_mutated() -> None:
    landscape = RosenbrockLandscape(dim=3)
    x, v, xi = np.ones(3), np.arange(3.0), np.full(3, 0.1)
    copies = x.copy(), v.copy(), xi.copy()
    landscape.loss(x, xi)
    landscape.grad(x, xi)
    landscape.hvp(x, v, xi)
    for original, copy in zip((x, v, xi), copies):
        np.testing.assert_array_equal(original, copy)


def test_invalid_inputs_are_rejected() -> None:
    landscape = RosenbrockLandscape()
    for bad in (np.ones(3), np.ones((2, 1)), np.array([np.nan, 1.0]), np.ones(2, np.float32)):
        with pytest.raises(ValueError):
            landscape.loss(bad)
    with pytest.raises(ValueError):
        landscape.grad(np.ones(2), np.ones(3))
    with pytest.raises(ValueError):
        landscape.hvp(np.ones(2), np.ones(3))
    for kwargs in ({"dim": 1}, {"dim": 2.0}, {"b": 0.0}, {"a": np.inf}, {"init_scale": -1}):
        with pytest.raises(ValueError):
            RosenbrockLandscape(**kwargs)
