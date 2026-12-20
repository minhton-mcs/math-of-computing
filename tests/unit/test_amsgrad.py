"""Unit tests for the AMSGrad optimizer adapter (Work Package C)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from math_of_computing.core import Optimizer, StepContext
from math_of_computing.environment import OptimizationEnvironment
from math_of_computing.landscapes.reddi_online import ReddiOnlineLandscape
from math_of_computing.optimizers import get_optimizer
from math_of_computing.optimizers.amsgrad import AMSGrad


def test_amsgrad_is_registered_and_uses_original_reddi_default() -> None:
    optimizer = get_optimizer("amsgrad")
    assert isinstance(optimizer, AMSGrad)
    assert isinstance(optimizer, Optimizer)
    assert optimizer.name == "amsgrad"
    assert optimizer.variant == "reddi-original"


def test_initialize_creates_zero_float64_state_without_mutating_params() -> None:
    optimizer = AMSGrad()
    params = np.array([1.5, -2.25, 0.0], dtype=np.float64)
    snapshot = params.copy()

    state = optimizer.initialize(params)

    np.testing.assert_array_equal(params, snapshot)
    assert state["step"] == 0
    assert state["variant"] == "reddi-original"
    for key in ("m", "v", "v_hat"):
        assert state[key].dtype == np.float64
        assert state[key].shape == params.shape
        np.testing.assert_array_equal(state[key], np.zeros_like(params))


def test_reddi_original_exact_recurrence_and_epsilon_outside_sqrt() -> None:
    lr = 0.1
    beta1 = 0.5
    beta2 = 0.8
    eps = 0.25  # Large eps distinguishes sqrt(v_hat) + eps from sqrt(v_hat + eps)
    optimizer = AMSGrad(
        learning_rate=lr,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        variant="reddi-original",
    )

    x0 = np.array([1.0, -0.5], dtype=np.float64)
    state0 = optimizer.initialize(x0)

    # Step 1: large gradient spike
    g1 = np.array([10.0, -4.0], dtype=np.float64)
    res1 = optimizer.step(
        x0, state0, lambda _p, _d: g1.copy(), StepContext(step=1)
    )

    m1_exp = (1.0 - beta1) * g1
    v1_exp = (1.0 - beta2) * (g1**2)
    vhat1_exp = v1_exp.copy()
    x1_exp = x0 - lr * m1_exp / (np.sqrt(vhat1_exp) + eps)

    np.testing.assert_allclose(res1.state["m"], m1_exp, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(res1.state["v"], v1_exp, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(res1.state["v_hat"], vhat1_exp, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(res1.params, x1_exp, rtol=1e-14, atol=1e-15)
    assert res1.params.dtype == np.float64

    # Step 2: small gradient -> v2 decreases, v_hat stays locked at v1
    g2 = np.array([1.0, 0.5], dtype=np.float64)
    res2 = optimizer.step(
        res1.params, res1.state, lambda _p, _d: g2.copy(), StepContext(step=2)
    )

    m2_exp = beta1 * m1_exp + (1.0 - beta1) * g2
    v2_exp = beta2 * v1_exp + (1.0 - beta2) * (g2**2)
    assert np.all(v2_exp < v1_exp)
    vhat2_exp = np.maximum(vhat1_exp, v2_exp)
    np.testing.assert_allclose(vhat2_exp, vhat1_exp, rtol=1e-15, atol=1e-15)
    x2_exp = x1_exp - lr * m2_exp / (np.sqrt(vhat2_exp) + eps)

    np.testing.assert_allclose(res2.state["m"], m2_exp, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(res2.state["v"], v2_exp, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(res2.state["v_hat"], vhat2_exp, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(res2.params, x2_exp, rtol=1e-14, atol=1e-15)


def test_bias_corrected_variant_is_explicit_and_exact() -> None:
    lr, beta1, beta2, eps = 0.05, 0.9, 0.999, 1e-8
    orig = AMSGrad(learning_rate=lr, beta1=beta1, beta2=beta2, eps=eps)
    corr = AMSGrad(
        learning_rate=lr,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        variant="bias-corrected",
    )

    x0 = np.array([0.5], dtype=np.float64)
    g1 = np.array([2.0], dtype=np.float64)

    res_orig = orig.step(x0, orig.initialize(x0), lambda _p, _d: g1, StepContext(step=1))
    res_corr = corr.step(x0, corr.initialize(x0), lambda _p, _d: g1, StepContext(step=1))

    # At step 1, debiased m_corrected = g1 and v_corrected = g1^2, whereas original uses
    # (1 - beta1) / sqrt(1 - beta2) = 0.1 / sqrt(0.001) != 1.
    expected_corr = x0 - lr * g1 / (np.abs(g1) + eps)
    np.testing.assert_allclose(res_corr.params, expected_corr, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(res_corr.state["v_hat"], g1**2, rtol=1e-14, atol=1e-15)
    assert not np.allclose(res_orig.params, res_corr.params)


def test_step_does_not_mutate_caller_params_or_state() -> None:
    optimizer = AMSGrad(learning_rate=0.1, beta1=0.5, beta2=0.9, eps=1e-8)
    params = np.array([1.0, -1.0], dtype=np.float64)
    state = optimizer.initialize(params)

    params_before = params.copy()
    state_before = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in state.items()}

    result = optimizer.step(
        params,
        state,
        lambda p, _d: 2.0 * p,
        StepContext(step=1),
    )

    np.testing.assert_array_equal(params, params_before)
    for key in ("m", "v", "v_hat"):
        np.testing.assert_array_equal(state[key], state_before[key])
        assert result.state[key] is not state[key]


def test_action_overrides_and_gamma_monotonicity_under_sqrt_decay() -> None:
    optimizer = AMSGrad(learning_rate=0.2, beta1=0.9, beta2=0.9, eps=0.0)
    x = np.array([1.0, -1.0], dtype=np.float64)
    state = optimizer.initialize(x)
    gradients = [
        np.array([10.0, 2.0], dtype=np.float64),
        np.array([1.0, 5.0], dtype=np.float64),
        np.array([0.5, 0.2], dtype=np.float64),
        np.array([0.1, 0.1], dtype=np.float64),
    ]

    prev_inv_lr = None
    prev_v_hat = np.zeros_like(x)
    for t, grad in enumerate(gradients, start=1):
        action = {
            "learning_rate": 0.2 / math.sqrt(t),
            "beta1": 0.9 * (0.8 ** (t - 1)),
        }
        result = optimizer.step(
            x, state, lambda _p, _d, g=grad: g, StepContext(step=t), action=action
        )
        assert np.all(result.state["v_hat"] >= prev_v_hat - 1e-15)
        inv_lr = result.diagnostics["inv_lr_scale"]
        if prev_inv_lr is not None:
            gamma_diff = inv_lr - prev_inv_lr
            assert np.all(gamma_diff >= -1e-12)
        prev_inv_lr = inv_lr
        prev_v_hat = result.state["v_hat"]
        x, state = result.params, result.state


@pytest.mark.parametrize(
    "kwargs",
    [
        {"learning_rate": 0.0},
        {"learning_rate": -1e-3},
        {"learning_rate": float("nan")},
        {"beta1": -0.1},
        {"beta1": 1.0},
        {"beta2": -0.1},
        {"beta2": 1.0},
        {"eps": -1e-8},
        {"variant": "unknown"},
    ],
)
def test_invalid_hyperparameters_raise_value_error(kwargs) -> None:
    with pytest.raises(ValueError):
        AMSGrad(**kwargs)


def test_step_rejects_invalid_inputs_state_and_actions() -> None:
    optimizer = AMSGrad(eps=0.0)
    x = np.array([1.0], dtype=np.float64)
    state = optimizer.initialize(x)
    ctx = StepContext(step=1)

    # Zero denominator when eps=0 and gradient is zero
    with pytest.raises(ValueError, match="denominator"):
        optimizer.step(x, state, lambda _p, _d: np.zeros_like(x), ctx)

    # Unknown action key
    with pytest.raises(ValueError, match="unsupported"):
        optimizer.step(x, state, lambda _p, _d: np.ones_like(x), ctx, action={"lr": 0.1})

    # Negative v_hat in state
    bad_state = {**state, "v_hat": np.array([-1.0], dtype=np.float64)}
    with pytest.raises(ValueError, match="non-negative"):
        optimizer.step(x, bad_state, lambda _p, _d: np.ones_like(x), ctx)

    # Wrong gradient shape
    with pytest.raises(ValueError, match="shape"):
        optimizer.step(x, state, lambda _p, _d: np.ones(2, dtype=np.float64), ctx)

    # Invalid context
    with pytest.raises(ValueError, match="StepContext"):
        optimizer.step(x, state, lambda _p, _d: np.ones_like(x), None)  # type: ignore[arg-type]


def test_amsgrad_converges_to_optimum_on_reddi_theorem1_landscape() -> None:
    landscape = ReddiOnlineLandscape.theorem1(c_value=3.0, init_value=1.0)
    beta2 = 1.0 / (1.0 + 3.0**2)
    optimizer = AMSGrad(learning_rate=0.5, beta1=0.0, beta2=beta2, eps=1e-12)
    env = OptimizationEnvironment(
        optimizer,
        landscape,
        context_factory=landscape.make_context_factory(),
    )
    env.reset(seed=0)

    x_final = np.array([1.0], dtype=np.float64)
    for step in range(1, 301):
        transition = env.step(action={"learning_rate": 0.5 / math.sqrt(step)})
        x_final = transition.state.params

    assert x_final[0] < -0.95
    np.testing.assert_allclose(landscape.optimal_point, np.array([-1.0]))
