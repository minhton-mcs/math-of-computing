"""Work package D: RMSProp adapter contract and update equations."""

import math

import numpy as np
import pytest

from math_of_computing.core import Optimizer, StepContext
from math_of_computing.environment import OptimizationEnvironment
from math_of_computing.optimizers import get_optimizer
from math_of_computing.optimizers.rmsprop import RMSProp


def _quadratic_grad(params, data):
    shift = 0.0 if data is None else data
    return 2.0 * params + shift


def test_rmsprop_is_registered_under_required_name() -> None:
    optimizer = get_optimizer("rmsprop")
    assert isinstance(optimizer, Optimizer)
    assert isinstance(optimizer, RMSProp)


def test_initialize_is_zero_with_parameter_geometry() -> None:
    state = RMSProp().initialize(np.array([1.0, -2.0, 3.0]))
    assert set(state) == {"square_avg"}
    np.testing.assert_array_equal(state["square_avg"], np.zeros(3))
    assert state["square_avg"].dtype == np.float64
    with pytest.raises(ValueError):
        RMSProp().initialize(np.zeros(3, dtype=np.float32))
    with pytest.raises(ValueError):
        RMSProp().initialize(np.zeros((2, 2)))


def test_first_step_matches_hand_computed_values() -> None:
    # g = [3, -4], rho = 0.5: v_1 = 0.5 * g**2 = [4.5, 8],
    # x_2 = x_1 - 0.1 * g / (sqrt(v_1) + eps), checked scalar by scalar.
    optimizer = RMSProp(learning_rate=0.1, rho=0.5, epsilon=1e-8)
    x = np.array([1.0, 2.0])
    gradient = np.array([3.0, -4.0])
    result = optimizer.step(x, optimizer.initialize(x), lambda p, _d: gradient, StepContext(step=1))
    np.testing.assert_array_equal(result.state["square_avg"], [4.5, 8.0])
    expected = [
        1.0 - 0.1 * 3.0 / (math.sqrt(4.5) + 1e-8),
        2.0 - 0.1 * -4.0 / (math.sqrt(8.0) + 1e-8),
    ]
    np.testing.assert_allclose(result.params, expected, rtol=0, atol=1e-15)
    assert result.params.dtype == np.float64
    assert result.diagnostics["step"] == 1
    assert result.diagnostics["learning_rate"] == 0.1


def test_first_step_magnitude_is_eta_over_sqrt_one_minus_rho() -> None:
    # Without bias correction, |dx| = eta * |g| / sqrt((1 - rho) g^2) = eta / sqrt(1 - rho).
    optimizer = RMSProp(learning_rate=0.01, rho=0.99, epsilon=1e-12)
    x = np.array([5.0, -7.0, 0.25])
    result = optimizer.step(x, optimizer.initialize(x), _quadratic_grad, StepContext(step=1))
    np.testing.assert_allclose(np.abs(result.params - x), 0.01 / math.sqrt(0.01), rtol=1e-9)


def test_multi_step_recursion_matches_explicit_reference() -> None:
    optimizer = RMSProp(learning_rate=0.05, rho=0.8, epsilon=1e-6)
    x = np.array([1.0, -0.5, 2.0])
    state = optimizer.initialize(x)
    x_ref, v_ref = x.copy(), np.zeros(3)
    for t in range(1, 8):
        shift = 0.1 * t
        result = optimizer.step(x, state, _quadratic_grad, StepContext(step=t, data=shift))
        g_ref = 2.0 * x_ref + shift
        v_ref = 0.8 * v_ref + 0.2 * g_ref * g_ref
        x_ref = x_ref - 0.05 * g_ref / (np.sqrt(v_ref) + 1e-6)
        np.testing.assert_allclose(result.state["square_avg"], v_ref, rtol=1e-14)
        np.testing.assert_allclose(result.params, x_ref, rtol=1e-14)
        x, state = result.params, result.state


def test_epsilon_is_outside_the_square_root_and_zero_gradient_is_a_fixed_point() -> None:
    optimizer = RMSProp(learning_rate=1.0, rho=0.0, epsilon=0.5)
    x = np.array([0.0, 1.0])
    result = optimizer.step(
        x, optimizer.initialize(x), lambda p, _d: np.array([0.0, 4.0]), StepContext(step=1)
    )
    # rho = 0 gives v = g^2, so the step is g / (|g| + eps) = 4 / 4.5, not 4 / sqrt(16.5).
    np.testing.assert_allclose(result.params, [0.0, 1.0 - 4.0 / 4.5], rtol=0, atol=1e-15)


def test_step_does_not_mutate_inputs() -> None:
    x = np.array([1.0, 2.0])
    square_avg = np.array([0.5, 0.25])
    state = {"square_avg": square_avg}
    x_before, v_before = x.copy(), square_avg.copy()

    def mutating_grad(params, _data):
        params[0] = 99.0
        return np.ones_like(params)

    result = RMSProp().step(x, state, mutating_grad, StepContext(step=3))
    np.testing.assert_array_equal(x, x_before)
    np.testing.assert_array_equal(square_avg, v_before)
    assert result.state["square_avg"] is not square_avg


def test_action_overrides_learning_rate_for_one_step_only() -> None:
    optimizer = RMSProp(learning_rate=0.1, rho=0.0, epsilon=1e-12)
    x = np.array([1.0])
    state = optimizer.initialize(x)
    overridden = optimizer.step(
        x, state, _quadratic_grad, StepContext(step=1), {"learning_rate": 0.25}
    )
    assert overridden.params[0] == pytest.approx(1.0 - 0.25)
    default = optimizer.step(x, state, _quadratic_grad, StepContext(step=2))
    assert default.params[0] == pytest.approx(1.0 - 0.1)


@pytest.mark.parametrize("rate", [0.0, -1.0, np.inf, np.nan, True, "fast"])
def test_invalid_learning_rates_are_rejected(rate) -> None:
    with pytest.raises(ValueError):
        RMSProp(learning_rate=rate)
    optimizer = RMSProp()
    with pytest.raises(ValueError):
        optimizer.step(
            np.ones(1),
            optimizer.initialize(np.ones(1)),
            _quadratic_grad,
            StepContext(step=1),
            {"learning_rate": rate},
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rho": 1.0},
        {"rho": -0.1},
        {"rho": np.nan},
        {"rho": True},
        {"epsilon": 0.0},
        {"epsilon": -1e-8},
        {"epsilon": np.inf},
    ],
)
def test_invalid_hyperparameters_are_rejected(kwargs) -> None:
    with pytest.raises(ValueError):
        RMSProp(**kwargs)


def test_invalid_inputs_are_rejected() -> None:
    optimizer = RMSProp()
    state = optimizer.initialize(np.ones(1))
    with pytest.raises(ValueError, match="action"):
        optimizer.step(np.ones(1), state, _quadratic_grad, StepContext(step=1), {"rho": 0.5})
    with pytest.raises(ValueError, match="square_avg"):
        optimizer.step(np.ones(1), {}, _quadratic_grad, StepContext(step=1))
    with pytest.raises(ValueError, match="shape"):
        optimizer.step(np.ones(2), state, _quadratic_grad, StepContext(step=1))
    with pytest.raises(ValueError, match="nonnegative"):
        optimizer.step(
            np.ones(1), {"square_avg": np.array([-1.0])}, _quadratic_grad, StepContext(step=1)
        )
    with pytest.raises(ValueError, match="shape"):
        optimizer.step(
            np.ones(2),
            optimizer.initialize(np.ones(2)),
            lambda p, _d: np.ones(3),
            StepContext(step=1),
        )
    with pytest.raises(ValueError):
        optimizer.step(
            np.ones(1), state, lambda p, _d: np.array([np.nan]), StepContext(step=1)
        )
    with pytest.raises(ValueError, match="non-finite"):
        optimizer.step(
            np.ones(1), state, lambda p, _d: np.array([1e200]), StepContext(step=1)
        )


def test_environment_run_is_seeded_and_exposes_state() -> None:
    class _NoisyQuadratic:
        name = "noisy-quadratic"

        def initialize(self, seed):
            return np.array([1.0, -1.0])

        def loss(self, params, context=None):
            return float(params @ params)

        def grad(self, params, context=None):
            return 2.0 * params + (0.0 if context is None else context)

        def gradient_check_cases(self):
            return ()

    def run(seed):
        environment = OptimizationEnvironment(
            RMSProp(learning_rate=0.05),
            _NoisyQuadratic(),
            context_factory=lambda rng, _step: 0.1 * rng.standard_normal(2),
        )
        environment.reset(seed)
        return [environment.step() for _ in range(5)]

    first, again = run(7), run(7)
    for a, b in zip(first, again):
        np.testing.assert_array_equal(a.state.params, b.state.params)
    assert set(first[-1].diagnostics["optimizer_state"]) == {"square_avg"}
    assert not np.array_equal(first[-1].state.params, run(8)[-1].state.params)
