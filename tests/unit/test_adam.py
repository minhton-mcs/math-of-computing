import numpy as np

from math_of_computing.core import StepContext
from math_of_computing.optimizers.adam import Adam


def test_adam_two_step_moments_and_parameter_updates():
    eps = 0.125
    learning_rate = 0.25
    optimizer = Adam(learning_rate=learning_rate, beta1=0.5, beta2=0.5, eps=eps)
    initial = np.array([0.0], dtype=np.float64)
    expected_first = -learning_rate * 2.0 / (2.0 + eps)
    expected_second = expected_first - learning_rate * (4.0 / 3.0) / (np.sqrt(2.0) + eps)

    def gradient(params, frozen_gradient):
        return frozen_gradient

    first = optimizer.step(
        initial, optimizer.initialize(initial), gradient, StepContext(1, np.array([2.0]))
    )
    second = optimizer.step(
        first.params, first.state, gradient, StepContext(2, np.array([1.0]))
    )

    np.testing.assert_allclose(first.state["m"], [1.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(first.state["v"], [2.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(first.params, [expected_first], rtol=0, atol=1e-12)
    np.testing.assert_allclose(second.state["m"], [1.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(second.state["v"], [1.5], rtol=0, atol=1e-12)
    np.testing.assert_allclose(second.params, [expected_second], rtol=0, atol=1e-12)
