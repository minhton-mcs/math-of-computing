"""Exercise environment state, frozen contexts, projection, and reproducibility."""

import numpy as np
import pytest

from math_of_computing.core import GradientCheckCase, StepResult
from math_of_computing.environment import OptimizationEnvironment
from math_of_computing.landscapes.rosenbrock import RosenbrockLandscape
from math_of_computing.optimizers.registry import get_optimizer


class _TestOptimizer:
    name = "test-optimizer"

    def initialize(self, params):
        return {"updates": 0}

    def step(self, params, state, gradient_fn, context, action=None):
        first = gradient_fn(params, context.data)
        second = gradient_fn(params, context.data)
        np.testing.assert_array_equal(first, second)
        learning_rate = (action or {}).get("learning_rate", 1.0)
        return StepResult(
            params=params - learning_rate * first,
            state={"updates": state["updates"] + 1},
        )


class _TestProjectedLandscape:
    name = "test-landscape"

    def initialize(self, seed):
        return np.array([0.5], dtype=np.float64)

    def loss(self, params, context=None):
        return float(params @ params)

    def grad(self, params, context=None):
        return np.full_like(params, context)

    def project(self, params):
        return np.clip(params, -1.0, 1.0).astype(np.float64)

    def gradient_check_cases(self):
        return (GradientCheckCase("unused", np.array([0.5], dtype=np.float64)),)


def _make_environment():
    return OptimizationEnvironment(
        _TestOptimizer(),
        _TestProjectedLandscape(),
        context_factory=lambda rng, _step: float(rng.normal()),
    )


def test_environment_is_seeded_and_applies_projection() -> None:
    first = _make_environment()
    second = _make_environment()
    first.reset(42)
    second.reset(42)
    transition_a = first.step({"learning_rate": 100.0})
    transition_b = second.step({"learning_rate": 100.0})
    np.testing.assert_array_equal(transition_a.state.params, transition_b.state.params)
    assert transition_a.state.step == 1
    assert np.all(np.abs(transition_a.state.params) <= 1.0)


def test_gd_uses_frozen_rosenbrock_noise() -> None:
    landscape = RosenbrockLandscape(dim=2)
    noise = np.array([0.25, -0.5], dtype=np.float64)
    environment = OptimizationEnvironment(
        get_optimizer("gd"), landscape, context_factory=lambda _rng, _step: noise
    )
    initial_params = environment.reset(0).params
    eta = 0.001
    expected_params = initial_params - eta * landscape.grad(initial_params, noise)

    transition = environment.step({"eta": eta})

    np.testing.assert_array_equal(transition.state.params, expected_params)
    assert transition.loss == landscape.loss(expected_params, noise)


@pytest.mark.parametrize("method", ["heavy-ball", "nesterov"])
def test_momentum_uses_frozen_rosenbrock_noise(method: str) -> None:
    landscape = RosenbrockLandscape(dim=2)
    noise_by_step = (np.array([0.25, -0.5]), np.array([-0.5, 0.25]))
    calls = []

    def sample_noise(_rng, step):
        calls.append(step)
        return noise_by_step[step - 1]

    env = OptimizationEnvironment(get_optimizer(method), landscape, sample_noise)
    expected = env.reset(0).params
    momentum = np.zeros_like(expected)
    eta, beta = 0.0005, 0.8
    for step, noise in enumerate(noise_by_step, 1):
        evaluation_point = expected + beta * momentum if method == "nesterov" else expected
        momentum = beta * momentum - eta * landscape.grad(evaluation_point, noise)
        expected = expected + momentum
        transition = env.step({"eta": eta, "beta": beta})
        assert transition.state.step == step
        np.testing.assert_array_equal(transition.state.params, expected)
        assert transition.loss == landscape.loss(expected, noise)
    assert calls == [1, 2]
