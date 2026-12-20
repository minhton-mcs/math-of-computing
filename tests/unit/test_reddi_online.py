"""Unit tests for the ReddiOnlineLandscape adapter (Work Package C)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from math_of_computing.core import Landscape, ProjectedLandscape, StepContext
from math_of_computing.environment import OptimizationEnvironment
from math_of_computing.landscapes import get_landscape
from math_of_computing.landscapes.reddi_online import ReddiOnlineLandscape
from math_of_computing.optimizers.amsgrad import AMSGrad
from math_of_computing.verification import check_gradient


def test_reddi_landscape_is_registered_and_projected() -> None:
    landscape = get_landscape("reddi-online")
    assert isinstance(landscape, ReddiOnlineLandscape)
    assert isinstance(landscape, Landscape)
    assert isinstance(landscape, ProjectedLandscape)
    assert landscape.name == "reddi-online"


def test_initialize_is_seeded_float64_and_within_bounds() -> None:
    landscape = ReddiOnlineLandscape(bound=1.0)
    first = landscape.initialize(seed=7)
    second = landscape.initialize(seed=7)
    other = landscape.initialize(seed=8)

    assert first.dtype == np.float64
    assert first.shape == (1,)
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)
    assert -1.0 <= first[0] <= 1.0


def test_deterministic_sequence_loss_grad_project_and_non_mutation() -> None:
    landscape = ReddiOnlineLandscape.theorem1(c_value=5.0, init_value=1.0)
    x = np.array([0.4], dtype=np.float64)
    snapshot = x.copy()

    # t = 1 (1 mod 3 == 1) -> spike +5x
    assert landscape.loss(x, 1) == pytest.approx(2.0)
    np.testing.assert_allclose(landscape.grad(x, 1), np.array([5.0]))

    # t = 2, 3 -> regular -x
    assert landscape.loss(x, 2) == pytest.approx(-0.4)
    np.testing.assert_allclose(landscape.grad(x, 2), np.array([-1.0]))
    assert landscape.loss(x, StepContext(step=3)) == pytest.approx(-0.4)
    np.testing.assert_allclose(landscape.grad(x, StepContext(step=3)), np.array([-1.0]))

    # t = 4 (4 mod 3 == 1) -> spike +5x
    assert landscape.loss(x, {"step": 4}) == pytest.approx(2.0)
    assert landscape.loss(x, None) == pytest.approx(2.0)

    # Projection clips without mutating caller input
    outside = np.array([2.5], dtype=np.float64)
    projected = landscape.project(outside)
    np.testing.assert_array_equal(outside, np.array([2.5], dtype=np.float64))
    np.testing.assert_array_equal(projected, np.array([1.0], dtype=np.float64))
    np.testing.assert_array_equal(
        landscape.project(np.array([-3.0], dtype=np.float64)),
        np.array([-1.0], dtype=np.float64),
    )
    np.testing.assert_array_equal(x, snapshot)


def test_all_paper_factory_presets_have_expected_slopes_and_optima() -> None:
    t1 = ReddiOnlineLandscape.theorem1(c_value=3.0)
    assert t1.expected_slope == pytest.approx((3.0 - 2.0) / 3.0)
    np.testing.assert_array_equal(t1.optimal_point, np.array([-1.0]))

    t2 = ReddiOnlineLandscape.theorem2(c_value=6)
    assert t2.period == 6
    assert t2.expected_slope == pytest.approx((6.0 - 5.0) / 6.0)
    np.testing.assert_array_equal(t2.optimal_point, np.array([-1.0]))

    t3 = ReddiOnlineLandscape.theorem3(c_value=100.0, delta=0.2)
    assert t3.mode == "stochastic"
    assert t3.expected_slope == pytest.approx(0.2)
    np.testing.assert_array_equal(t3.optimal_point, np.array([-1.0]))

    syn_online = ReddiOnlineLandscape.synthetic_online()
    assert syn_online.period == 101
    assert syn_online.expected_slope == pytest.approx((1010.0 - 100.0 * 10.0) / 101.0)
    np.testing.assert_array_equal(syn_online.optimal_point, np.array([-1.0]))

    syn_stoch = ReddiOnlineLandscape.synthetic_stochastic()
    assert syn_stoch.expected_slope == pytest.approx(0.01 * 1010.0 - 0.99 * 10.0)
    np.testing.assert_array_equal(syn_stoch.optimal_point, np.array([-1.0]))

    t6 = ReddiOnlineLandscape.theorem6(c_value=4.0, eps=0.25)
    assert t6.c_value == pytest.approx(4.0 * math.sqrt(0.25))
    assert t6.negative_slope == pytest.approx(math.sqrt(0.25))
    np.testing.assert_array_equal(t6.optimal_point, np.array([-1.0]))


def test_gradient_checks_pass_below_1e_6() -> None:
    landscape = ReddiOnlineLandscape()
    for case in landscape.gradient_check_cases():
        error = check_gradient(
            landscape.loss,
            landscape.grad,
            case.params,
            case.context,
            case.step_size,
        )
        assert error.passed, f"{case.case_id}: {error}"

    # Also verify stochastic explicit slope context
    stoch = ReddiOnlineLandscape.synthetic_stochastic()
    for is_spike in (True, False):
        error = check_gradient(
            stoch.loss,
            stoch.grad,
            np.array([0.3], dtype=np.float64),
            {"is_spike": is_spike},
        )
        assert error.passed, error


def test_stochastic_environment_context_is_frozen_and_seeded() -> None:
    landscape = ReddiOnlineLandscape.synthetic_stochastic(init_value=0.0)
    opt_a = AMSGrad(learning_rate=0.1, beta1=0.9, beta2=0.99, eps=1e-8)
    opt_b = AMSGrad(learning_rate=0.1, beta1=0.9, beta2=0.99, eps=1e-8)

    env_a = OptimizationEnvironment(
        opt_a, landscape, context_factory=landscape.make_context_factory()
    )
    env_b = OptimizationEnvironment(
        opt_b, landscape, context_factory=landscape.make_context_factory()
    )
    env_a.reset(seed=123)
    env_b.reset(seed=123)

    for _ in range(25):
        tr_a = env_a.step()
        tr_b = env_b.step()
        np.testing.assert_array_equal(tr_a.state.params, tr_b.state.params)
        assert tr_a.loss == tr_b.loss
        assert -1.0 <= tr_a.state.params[0] <= 1.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"c_value": 0.0},
        {"negative_slope": -1.0},
        {"period": 1},
        {"bound": 0.0},
        {"mode": "invalid"},
        {"mode": "stochastic", "spike_prob": None},
        {"mode": "stochastic", "spike_prob": 1.0},
        {"init_value": 2.0},
    ],
)
def test_invalid_constructor_arguments_raise_value_error(kwargs) -> None:
    with pytest.raises(ValueError):
        ReddiOnlineLandscape(**kwargs)


def test_invalid_params_and_contexts_raise_value_error() -> None:
    landscape = ReddiOnlineLandscape()
    x = np.array([0.5], dtype=np.float64)

    with pytest.raises(ValueError, match="shape"):
        landscape.loss(np.array([0.5, 0.5], dtype=np.float64), 1)
    with pytest.raises(ValueError, match="float64"):
        landscape.grad(np.array([0.5], dtype=np.float32), 1)
    with pytest.raises(ValueError):
        landscape.loss(x, True)
    with pytest.raises(ValueError):
        landscape.loss(x, 0)
    with pytest.raises(ValueError):
        landscape.grad(x, {"unknown": 1})
    with pytest.raises(ValueError):
        landscape.initialize(True)  # type: ignore[arg-type]
