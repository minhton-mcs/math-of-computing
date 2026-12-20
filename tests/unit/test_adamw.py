import numpy as np
import pytest

from math_of_computing.core import StepContext
from math_of_computing.optimizers import get_optimizer
from math_of_computing.optimizers.adam import Adam
from math_of_computing.optimizers.adamw import AdamW


@pytest.mark.parametrize("decay", [0.0, 0.2])
def test_adamw_decay_only_affects_the_old_parameters(decay):
    assert isinstance(get_optimizer("adamw"), AdamW)
    options = dict(learning_rate=0.1, beta1=0.5, beta2=0.5, eps=0.125)
    adam = Adam(**options)
    opt = AdamW(weight_decay=decay, **options)
    x = np.array([2., -1.])
    state = opt.initialize(x)
    for t, values in enumerate(([0., 0.], [2., -2.], [1., 0.]), 1):
        context = StepContext(t, np.array(values))
        action = {"learning_rate": 0.25} if t == 2 else None
        rate = 0.25 if t == 2 else 0.1
        original = x.copy()
        old_m, old_v = state["m"].copy(), state["v"].copy()
        base = adam.step(x, state, lambda _, g: g, context, action)
        result = opt.step(x, state, lambda _, g: g, context, action)
        np.testing.assert_allclose(result.params, base.params - rate * decay * original,
                                   rtol=0, atol=1e-14)
        if t == 1:
            np.testing.assert_allclose(result.params, (1 - rate * decay) * original)
        np.testing.assert_array_equal(original, x)
        for key, old in (("m", old_m), ("v", old_v)):
            np.testing.assert_array_equal(old, state[key])
            np.testing.assert_array_equal(result.state[key], base.state[key])
            assert not np.shares_memory(state[key], result.state[key])
        assert result.params.dtype == np.float64 and result.state["step"] == t
        x, state = result.params, result.state
    np.testing.assert_array_equal(state["m"], [1., -0.5])
    np.testing.assert_array_equal(state["v"], [1.5, 1.])


@pytest.mark.parametrize("decay", [-0.1, True, np.nan, np.inf])
def test_adamw_rejects_invalid_weight_decay(decay):
    with pytest.raises(ValueError, match="weight_decay"):
        AdamW(weight_decay=decay)
