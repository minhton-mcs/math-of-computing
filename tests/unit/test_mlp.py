"""Work package D: bias-free tanh MLP landscape values, derivatives, and HVP."""

import math

import numpy as np
import pytest

from math_of_computing.core import HvpLandscape, Landscape
from math_of_computing.landscapes import get_landscape
from math_of_computing.landscapes.mlp import MlpLandscape
from math_of_computing.verification import check_gradient


def _scalar_loss(landscape, params):
    """Independent loop-based reference for the half mean squared error."""
    w, v = landscape.unpack(params)
    total = 0.0
    for x_i, y_i in zip(landscape.inputs, landscape.targets):
        f_i = sum(v[j] * math.tanh(float(w[j] @ x_i)) for j in range(len(v)))
        total += (f_i - y_i) ** 2
    return total / (2 * len(landscape.targets))


def _finite_difference_hessian(landscape, params, h=1e-5):
    columns = []
    for k in range(params.size):
        e = np.zeros_like(params)
        e[k] = h
        columns.append((landscape.grad(params + e) - landscape.grad(params - e)) / (2 * h))
    return np.array(columns).T


def _landscapes():
    rng = np.random.default_rng(7)
    inputs = rng.normal(size=(9, 2))
    return (
        MlpLandscape(),
        MlpLandscape(inputs=inputs, targets=rng.normal(size=9), hidden_width=3),
        MlpLandscape(inputs=np.array([[1.0]]), targets=np.array([1.0]), hidden_width=1),
    )


def test_registered_with_hvp_capability_and_anchor_defaults() -> None:
    landscape = get_landscape("mlp")
    assert isinstance(landscape, MlpLandscape)
    assert isinstance(landscape, Landscape)
    assert isinstance(landscape, HvpLandscape)
    assert landscape.num_params == 8
    np.testing.assert_array_equal(landscape.inputs[:, 0], np.linspace(-1, 1, 33))
    np.testing.assert_array_equal(landscape.targets, np.sin(3 * np.linspace(-1, 1, 33)))


def test_initialize_matches_documented_seeded_normal() -> None:
    landscape = MlpLandscape()
    expected = np.random.default_rng(5).normal(0.0, 0.1, 8)
    np.testing.assert_array_equal(landscape.initialize(5), expected)
    assert not np.array_equal(landscape.initialize(5), landscape.initialize(6))
    with pytest.raises(ValueError):
        landscape.initialize(True)


def test_packing_round_trip_and_layout() -> None:
    landscape = MlpLandscape(inputs=np.zeros((2, 3)), targets=np.zeros(2), hidden_width=2)
    params = np.arange(8, dtype=np.float64)
    w, v = landscape.unpack(params)
    np.testing.assert_array_equal(w, [[0, 1, 2], [3, 4, 5]])
    np.testing.assert_array_equal(v, [6, 7])
    np.testing.assert_array_equal(landscape.pack(w, v), params)


def test_loss_and_gradient_match_hand_computed_single_unit() -> None:
    # f = v tanh(w x) with x = 0.5, y = 0.2, w = 2, v = 3: a = 1, r = 3 tanh(1) - 0.2.
    landscape = MlpLandscape(inputs=np.array([[0.5]]), targets=np.array([0.2]), hidden_width=1)
    params = np.array([2.0, 3.0])
    t = math.tanh(1.0)
    r = 3.0 * t - 0.2
    assert landscape.loss(params) == pytest.approx(0.5 * r * r, rel=1e-15)
    np.testing.assert_allclose(
        landscape.grad(params), [r * 3.0 * (1 - t * t) * 0.5, r * t], rtol=1e-14
    )


@pytest.mark.parametrize("index", [0, 1, 2])
def test_loss_matches_loop_reference(index) -> None:
    landscape = _landscapes()[index]
    params = np.random.default_rng(index).normal(size=landscape.num_params)
    assert landscape.loss(params) == pytest.approx(_scalar_loss(landscape, params), rel=1e-13)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_gradient_passes_central_difference_contract(index) -> None:
    landscape = _landscapes()[index]
    for case in landscape.gradient_check_cases():
        error = check_gradient(landscape.loss, landscape.grad, case.params, case.context)
        assert error.passed, (case.case_id, error)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_hvp_and_dense_hessian_agree_with_finite_differences(index) -> None:
    landscape = _landscapes()[index]
    rng = np.random.default_rng(100 + index)
    for params in (landscape.initialize(3), rng.uniform(-2, 2, landscape.num_params)):
        dense = landscape.hessian(params)
        reference = _finite_difference_hessian(landscape, params)
        np.testing.assert_allclose(dense, dense.T, rtol=0, atol=1e-14)
        scale = max(1.0, np.abs(reference).max())
        np.testing.assert_allclose(dense, reference, rtol=0, atol=1e-7 * scale)
        for _ in range(3):
            direction = rng.normal(size=landscape.num_params)
            hv = landscape.hvp(params, direction)
            np.testing.assert_allclose(hv, dense @ direction, rtol=1e-12, atol=1e-13)


def test_pdf_saddle_has_zero_gradient_and_indefinite_hessian() -> None:
    # v tanh(w x), sample (1, 1), origin: gradient 0 and Hessian [[0, -1], [-1, 0]].
    landscape = MlpLandscape(inputs=np.array([[1.0]]), targets=np.array([1.0]), hidden_width=1)
    origin = np.zeros(2)
    assert landscape.loss(origin) == 0.5
    np.testing.assert_array_equal(landscape.grad(origin), [0.0, 0.0])
    np.testing.assert_array_equal(landscape.hessian(origin), [[0.0, -1.0], [-1.0, 0.0]])
    np.testing.assert_array_equal(landscape.hvp(origin, np.array([1.0, 1.0])), [-1.0, -1.0])


def test_near_saddle_case_has_vanishing_gradient_and_hessian() -> None:
    # Samples (1, 1), (2, -0.5): residual-weighted curvature sum r_i x_i = -1 + 1 = 0.
    landscape = MlpLandscape(
        inputs=np.array([[1.0], [2.0]]), targets=np.array([1.0, -0.5]), hidden_width=1
    )
    origin = np.zeros(2)
    np.testing.assert_array_equal(landscape.grad(origin), [0.0, 0.0])
    np.testing.assert_array_equal(landscape.hessian(origin), np.zeros((2, 2)))


def test_inputs_are_not_mutated() -> None:
    landscape = MlpLandscape()
    params = landscape.initialize(1)
    direction = np.ones(8)
    before_p, before_d = params.copy(), direction.copy()
    landscape.loss(params)
    landscape.grad(params)
    landscape.hvp(params, direction)
    landscape.hessian(params)
    np.testing.assert_array_equal(params, before_p)
    np.testing.assert_array_equal(direction, before_d)


def test_invalid_inputs_are_rejected() -> None:
    landscape = MlpLandscape()
    with pytest.raises(ValueError, match="shape"):
        landscape.loss(np.zeros(7))
    with pytest.raises(ValueError):
        landscape.grad(np.zeros(8, dtype=np.float32))
    with pytest.raises(ValueError, match="context"):
        landscape.grad(np.zeros(8), context=np.zeros(8))
    with pytest.raises(ValueError, match="vector"):
        landscape.hvp(np.zeros(8), np.zeros(3))
    with pytest.raises(ValueError):
        MlpLandscape(hidden_width=0)
    with pytest.raises(ValueError):
        MlpLandscape(inputs=np.zeros((3, 2)))  # default sin targets need d = 1
    with pytest.raises(ValueError):
        MlpLandscape(inputs=np.zeros((3, 1)), targets=np.zeros(4))
    with pytest.raises(ValueError):
        MlpLandscape(inputs=np.array([[np.nan]]), targets=np.zeros(1))
