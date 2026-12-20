"""Work package E: SGD adapter contract and update equation."""

import numpy as np
import pytest

from math_of_computing.core import Optimizer, StepContext
from math_of_computing.environment import OptimizationEnvironment
from math_of_computing.optimizers import get_optimizer
from math_of_computing.optimizers.sgd import SGD


def _quadratic_grad(params, data):
    shift = 0.0 if data is None else data
    return 2.0 * params + shift


def test_sgd_is_registered_under_required_name() -> None:
    optimizer = get_optimizer("sgd")
    assert isinstance(optimizer, Optimizer)
    assert isinstance(optimizer, SGD)


def test_initialize_is_empty_and_validates() -> None:
    assert SGD().initialize(np.zeros(3)) == {}
    with pytest.raises(ValueError):
        SGD().initialize(np.zeros(3, dtype=np.float32))


def test_step_applies_update_equation_exactly() -> None:
    optimizer = SGD(learning_rate=0.1)
    x = np.array([1.0, -2.0, 0.5])
    result = optimizer.step(x, {}, _quadratic_grad, StepContext(step=1, data=0.3))
    expected = x - 0.1 * (2.0 * x + 0.3)
    np.testing.assert_array_equal(result.params, expected)
    assert result.params.dtype == np.float64
    assert result.state == {}
    assert result.diagnostics["step"] == 1
    assert result.diagnostics["learning_rate"] == 0.1


def test_step_does_not_mutate_inputs() -> None:
    x = np.array([1.0, 2.0])
    before = x.copy()

    def mutating_grad(params, _data):
        params[0] = 99.0
        return np.ones_like(params)

    result = SGD(learning_rate=0.5).step(x, {}, mutating_grad, StepContext(step=1))
    np.testing.assert_array_equal(x, before)
    np.testing.assert_array_equal(result.params, before - 0.5)


def test_action_overrides_learning_rate_for_one_step_only() -> None:
    optimizer = SGD(learning_rate=0.1)
    x = np.array([1.0])
    overridden = optimizer.step(
        x, {}, _quadratic_grad, StepContext(step=1), {"learning_rate": 0.25}
    )
    assert overridden.params[0] == pytest.approx(1.0 - 0.25 * 2.0)
    default = optimizer.step(x, {}, _quadratic_grad, StepContext(step=2))
    assert default.params[0] == pytest.approx(1.0 - 0.1 * 2.0)


@pytest.mark.parametrize("rate", [0.0, -1.0, np.inf, np.nan, True, "fast"])
def test_invalid_learning_rates_are_rejected(rate) -> None:
    with pytest.raises(ValueError):
        SGD(learning_rate=rate)
    with pytest.raises(ValueError):
        SGD().step(
            np.ones(1), {}, _quadratic_grad, StepContext(step=1), {"learning_rate": rate}
        )


def test_invalid_inputs_are_rejected() -> None:
    optimizer = SGD()
    with pytest.raises(ValueError, match="action"):
        optimizer.step(np.ones(1), {}, _quadratic_grad, StepContext(step=1), {"beta": 0.9})
    with pytest.raises(ValueError, match="stateless"):
        optimizer.step(np.ones(1), {"v": 1}, _quadratic_grad, StepContext(step=1))
    with pytest.raises(ValueError, match="shape"):
        optimizer.step(
            np.ones(2), {}, lambda p, _d: np.ones(3), StepContext(step=1)
        )
    with pytest.raises(ValueError):
        optimizer.step(
            np.ones(1), {}, lambda p, _d: np.array([np.nan]), StepContext(step=1)
        )
    with pytest.raises(ValueError, match="non-finite"):
        SGD(learning_rate=1e308).step(
            np.ones(1), {}, lambda p, _d: np.array([1e308]), StepContext(step=1)
        )


def test_gradient_sees_frozen_context_and_environment_is_reproducible() -> None:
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
            SGD(learning_rate=0.1),
            _NoisyQuadratic(),
            context_factory=lambda rng, _step: rng.standard_normal(2),
        )
        environment.reset(seed)
        return [environment.step().state.params for _ in range(5)]

    for a, b in zip(run(7), run(7)):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(run(7)[-1], run(8)[-1])
