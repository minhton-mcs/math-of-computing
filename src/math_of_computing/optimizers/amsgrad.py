"""AMSGrad optimizer following Reddi, Kale, and Kumar (2018), Algorithm 2."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np

from math_of_computing.core import (
    FloatArray,
    GradientFn,
    HyperparameterAction,
    OptimizerState,
    StepContext,
    StepResult,
    validated_vector,
)
from math_of_computing.optimizers.registry import register_optimizer

AMSGradVariant = Literal["reddi-original", "bias-corrected"]
_ALLOWED_VARIANTS: frozenset[str] = frozenset({"reddi-original", "bias-corrected"})
_ALLOWED_ACTION_KEYS: frozenset[str] = frozenset(
    {"learning_rate", "beta1", "beta2", "eps"}
)


def _validate_float(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _validate_hyperparameters(
    *,
    learning_rate: float,
    beta1: float,
    beta2: float,
    eps: float,
) -> tuple[float, float, float, float]:
    lr = _validate_float(learning_rate, name="learning_rate")
    b1 = _validate_float(beta1, name="beta1")
    b2 = _validate_float(beta2, name="beta2")
    epsilon = _validate_float(eps, name="eps")

    if lr <= 0.0:
        raise ValueError("learning_rate must be strictly positive")
    if not 0.0 <= b1 < 1.0:
        raise ValueError("beta1 must lie in [0, 1)")
    if not 0.0 <= b2 < 1.0:
        raise ValueError("beta2 must lie in [0, 1)")
    if epsilon < 0.0:
        raise ValueError("eps must be non-negative")
    return lr, b1, b2, epsilon


def _validate_state_vector(
    state: OptimizerState,
    key: str,
    *,
    expected_shape: tuple[int, ...],
    non_negative: bool = False,
) -> FloatArray:
    if key not in state:
        raise ValueError(f"AMSGrad state is missing required key: {key}")
    vector = validated_vector(state[key], name=f"state['{key}']")
    if vector.shape != expected_shape:
        raise ValueError(
            f"state['{key}'] shape {vector.shape} does not match params shape {expected_shape}"
        )
    if non_negative and np.any(vector < 0.0):
        raise ValueError(f"state['{key}'] must be elementwise non-negative")
    return vector


class AMSGrad:
    """AMSGrad optimizer adapter.

    Defaults to ``variant="reddi-original"``, which implements Algorithm 2 of
    Reddi, Kale, and Kumar (2018) verbatim (no bias correction on moments,
    elementwise running maximum ``v_hat_t = max(v_hat_{t-1}, v_t)``, and
    ``eps`` added outside the square root per ``docs/INTERFACES.md``).

    A bias-corrected variant is available only when explicitly constructed with
    ``variant="bias-corrected"`` and never replaces the anchor convention.
    """

    name = "amsgrad"

    def __init__(
        self,
        *,
        learning_rate: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        variant: AMSGradVariant = "reddi-original",
    ) -> None:
        if variant not in _ALLOWED_VARIANTS:
            raise ValueError(
                f"variant must be one of {sorted(_ALLOWED_VARIANTS)}, got {variant!r}"
            )
        lr, b1, b2, epsilon = _validate_hyperparameters(
            learning_rate=learning_rate,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
        )
        self.learning_rate = lr
        self.beta1 = b1
        self.beta2 = b2
        self.eps = epsilon
        self.variant: AMSGradVariant = variant

    def initialize(self, params: FloatArray) -> OptimizerState:
        vector = validated_vector(params, name="params")
        return {
            "m": np.zeros_like(vector, dtype=np.float64),
            "v": np.zeros_like(vector, dtype=np.float64),
            "v_hat": np.zeros_like(vector, dtype=np.float64),
            "step": 0,
            "variant": self.variant,
        }

    def step(
        self,
        params: FloatArray,
        state: OptimizerState,
        gradient_fn: GradientFn,
        context: StepContext,
        action: HyperparameterAction | None = None,
    ) -> StepResult:
        if not isinstance(context, StepContext):
            raise ValueError("context must be a StepContext instance")
        if not isinstance(state, Mapping):
            raise ValueError("state must be a mapping")

        x = validated_vector(params, name="params")
        m_prev = _validate_state_vector(state, "m", expected_shape=x.shape)
        v_prev = _validate_state_vector(
            state, "v", expected_shape=x.shape, non_negative=True
        )
        v_hat_prev = _validate_state_vector(
            state, "v_hat", expected_shape=x.shape, non_negative=True
        )

        lr, b1, b2, epsilon = self._resolve_hyperparameters(action)

        grad = validated_vector(gradient_fn(x.copy(), context.data), name="gradient")
        if grad.shape != x.shape:
            raise ValueError(
                f"gradient shape {grad.shape} does not match params shape {x.shape}"
            )

        m_next = b1 * m_prev + (1.0 - b1) * grad
        v_next = b2 * v_prev + (1.0 - b2) * (grad * grad)

        if self.variant == "reddi-original":
            m_eff = m_next
            v_hat_next = np.maximum(v_hat_prev, v_next)
        else:
            step_index = context.step
            m_eff = m_next / (1.0 - b1**step_index) if b1 > 0.0 else m_next
            v_corr = v_next / (1.0 - b2**step_index) if b2 > 0.0 else v_next
            v_hat_next = np.maximum(v_hat_prev, v_corr)

        sqrt_v_hat = np.sqrt(v_hat_next)
        denom = sqrt_v_hat + epsilon
        if np.any(denom <= 0.0) or not np.all(np.isfinite(denom)):
            raise ValueError(
                "AMSGrad denominator must be strictly positive and finite; "
                "use eps > 0 or nonzero gradients"
            )

        update = lr * (m_eff / denom)
        x_next = x - update

        next_state: dict[str, Any] = {
            "m": m_next.astype(np.float64, copy=False),
            "v": v_next.astype(np.float64, copy=False),
            "v_hat": v_hat_next.astype(np.float64, copy=False),
            "step": context.step,
            "variant": self.variant,
        }
        diagnostics: dict[str, Any] = {
            "variant": self.variant,
            "learning_rate": lr,
            "beta1": b1,
            "beta2": b2,
            "eps": epsilon,
            "grad_norm": float(np.linalg.norm(grad)),
            "update_norm": float(np.linalg.norm(update)),
            "inv_lr_scale": (sqrt_v_hat / lr).astype(np.float64, copy=False),
        }
        return StepResult(params=x_next, state=next_state, diagnostics=diagnostics)

    def _resolve_hyperparameters(
        self, action: HyperparameterAction | None
    ) -> tuple[float, float, float, float]:
        if action is None:
            return self.learning_rate, self.beta1, self.beta2, self.eps
        if not isinstance(action, Mapping):
            raise ValueError("action must be a mapping when provided")
        unknown = set(action) - _ALLOWED_ACTION_KEYS
        if unknown:
            raise ValueError(f"unsupported AMSGrad action keys: {sorted(unknown)}")
        return _validate_hyperparameters(
            learning_rate=action.get("learning_rate", self.learning_rate),
            beta1=action.get("beta1", self.beta1),
            beta2=action.get("beta2", self.beta2),
            eps=action.get("eps", self.eps),
        )


register_optimizer(AMSGrad())
