"""Exercise environment state, frozen contexts, projection, and reproducibility."""

import numpy as np

from math_of_computing.core import GradientCheckCase, StepResult
from math_of_computing.environment import OptimizationEnvironment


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
