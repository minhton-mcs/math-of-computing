import math

import numpy as np
import pytest

from math_of_computing.environment import OptimizationEnvironment
from math_of_computing.landscapes import get_landscape
from math_of_computing.landscapes.logistic_regression import LogisticRegressionLandscape
from math_of_computing.optimizers import get_optimizer
from math_of_computing.verification import check_gradient


def test_logistic_known_loss_gradient_and_nonmutation():
    model = LogisticRegressionLandscape(
        np.array([[2., 0.], [0., 1.], [1., -1.]]), np.array([1., 0., 1.])
    )
    x = model.initialize(0)
    assert model.loss(x) == pytest.approx(math.log(2))
    grad = model.grad(x)
    assert grad.dtype == x.dtype == np.float64
    assert grad.shape == x.shape == (3,)
    np.testing.assert_allclose(grad, [-0.5, 1/3, -1/6], atol=1e-15, rtol=0)
    np.testing.assert_array_equal(x, np.zeros(3))
    assert not np.shares_memory(x, grad)


def test_registered_logistic_gradient_and_nonzero_intercept():
    model = get_landscape("logistic-regression")
    assert isinstance(model, LogisticRegressionLandscape)
    for x in [c.params for c in model.gradient_check_cases()] + [np.array([0., 0., 2.])]:
        before = x.copy()
        error = check_gradient(model.loss, model.grad, x)
        assert error.passed, error
        np.testing.assert_array_equal(x, before)


def test_balanced_stationary_point_and_extreme_logits():
    model = LogisticRegressionLandscape(np.ones((2, 1)), np.array([0., 1.]))
    error = check_gradient(model.loss, model.grad, model.initialize(0))
    assert error.passed and error.relative_error is None
    for z in (-1000., 1000.):
        x = np.array([0., z])
        assert model.loss(x) == pytest.approx(500.)
        with np.errstate(over="raise"):
            grad = model.grad(x)
        np.testing.assert_allclose(grad, np.full(2, np.sign(z) / 2))


@pytest.mark.parametrize("name", ["adam", "adagrad", "adamw"])
def test_registered_adaptive_step_on_logistic(name):
    landscape = get_landscape("logistic-regression")
    env = OptimizationEnvironment(get_optimizer(name), landscape)
    initial = env.reset(7)
    result = env.step({"learning_rate": 0.05})
    assert result.state.step == 1
    assert result.loss == landscape.loss(result.state.params) < landscape.loss(initial.params)
    assert result.diagnostics["optimizer_state"]["step"] == 1
