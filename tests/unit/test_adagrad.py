import numpy as np

from math_of_computing.core import StepContext
from math_of_computing.optimizers import get_optimizer
from math_of_computing.optimizers.adagrad import AdaGrad


def test_adagrad_accumulates_per_coordinate_and_uses_current_rate():
    assert isinstance(get_optimizer("adagrad"), AdaGrad)
    opt = AdaGrad(learning_rate=0.1, eps=0.5)
    x = np.array([1., -2., 3.])
    state = opt.initialize(x)
    expected = x.copy()
    for t, (gradient, squares, rate) in enumerate([
        ([3., 0., -4.], [9., 0., 16.], 0.1),
        ([-4., 0., 3.], [25., 0., 25.], 0.2),
        ([0., 0., 0.], [25., 0., 25.], 0.1),
    ], 1):
        previous = x.copy()
        old_squares = state["sum_squares"].copy()
        g = np.array(gradient)
        out = opt.step(x, state, lambda _, data: data, StepContext(t, g),
                       {"learning_rate": rate} if t == 2 else None)
        expected = expected - rate * g / (np.sqrt(squares) + 0.5)
        np.testing.assert_allclose(out.params, expected, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(out.state["sum_squares"], squares)
        np.testing.assert_array_equal(state["sum_squares"], old_squares)
        np.testing.assert_array_equal(x, previous)
        np.testing.assert_array_equal(g, gradient)
        assert out.params.dtype == np.float64 and out.state["step"] == t
        assert not np.shares_memory(out.params, x)
        x, state = out.params, out.state
