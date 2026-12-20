"""RMSProp (Work package D).

Update rule (Tieleman and Hinton, 2012), with step ``t = context.step``
starting at 1 and coordinatewise operations::

    g_t     = gradient_fn(x_t, context.data)
    v_t     = rho * v_(t-1) + (1 - rho) * g_t**2,      v_0 = 0
    x_(t+1) = x_t - eta_t * g_t / (sqrt(v_t) + epsilon)

The state holds the exponential average of squared gradients ``square_avg``
(``v_t``), zero-initialized with the parameter geometry. Following
``docs/INTERFACES.md``, epsilon is added outside the square root. There is no
bias correction: early steps are larger than ``eta`` in magnitude because
``v_t`` starts at zero (``|x_2 - x_1| = eta/sqrt(1-rho)`` per nonzero
coordinate when ``epsilon`` is negligible). The step size ``eta_t`` is the
constructor ``learning_rate`` unless the per-step ``action`` overrides it with
a ``learning_rate`` entry.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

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

_ALLOWED_ACTIONS = frozenset({"learning_rate"})
_STATE_KEYS = frozenset({"square_avg"})


def _validated_real(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a real number")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a real number") from error
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _validated_learning_rate(value: object) -> float:
    rate = _validated_real(value, "learning_rate")
    if rate <= 0.0:
        raise ValueError("learning_rate must be finite and positive")
    return rate


class RMSProp:
    """RMSProp adapter: ``x <- x - eta * g / (sqrt(v) + eps)``."""

    name = "rmsprop"

    def __init__(
        self,
        learning_rate: float = 1e-3,
        rho: float = 0.9,
        epsilon: float = 1e-8,
    ) -> None:
        self.learning_rate = _validated_learning_rate(learning_rate)
        self.rho = _validated_real(rho, "rho")
        if not 0.0 <= self.rho < 1.0:
            raise ValueError("rho must lie in [0, 1)")
        self.epsilon = _validated_real(epsilon, "epsilon")
        if self.epsilon <= 0.0:
            raise ValueError("epsilon must be positive")

    def initialize(self, params: FloatArray) -> OptimizerState:
        params = validated_vector(params)
        return {"square_avg": np.zeros_like(params)}

    def step(
        self,
        params: FloatArray,
        state: OptimizerState,
        gradient_fn: GradientFn,
        context: StepContext,
        action: HyperparameterAction | None = None,
    ) -> StepResult:
        params = validated_vector(params)
        if not isinstance(context, StepContext):
            raise ValueError("context must be a StepContext")
        square_avg = self._validated_state(state, params.shape)

        learning_rate = self.learning_rate
        if action:
            unknown = set(action) - _ALLOWED_ACTIONS
            if unknown:
                raise ValueError(f"unsupported RMSProp action keys: {sorted(unknown)}")
            if "learning_rate" in action:
                learning_rate = _validated_learning_rate(action["learning_rate"])

        gradient = validated_vector(
            gradient_fn(params.copy(), context.data), name="gradient"
        )
        if gradient.shape != params.shape:
            raise ValueError("gradient shape must match params")

        with np.errstate(over="ignore", invalid="ignore"):
            new_square_avg = self.rho * square_avg + (1.0 - self.rho) * gradient**2
            denominator = np.sqrt(new_square_avg) + self.epsilon
            update = learning_rate * gradient / denominator
            new_params = params - update
        if not np.all(np.isfinite(new_square_avg)):
            raise ValueError("RMSProp second-moment average became non-finite")
        if not np.all(np.isfinite(new_params)):
            raise ValueError("RMSProp update produced non-finite parameters")

        return StepResult(
            params=new_params,
            state={"square_avg": new_square_avg},
            diagnostics={
                "step": context.step,
                "learning_rate": learning_rate,
                "gradient_norm": float(np.linalg.norm(gradient)),
                "update_norm": float(np.linalg.norm(update)),
                "effective_learning_rate": learning_rate / denominator,
            },
        )

    @staticmethod
    def _validated_state(state: OptimizerState, shape: tuple[int, ...]) -> FloatArray:
        if not isinstance(state, Mapping):
            raise ValueError("RMSProp state must be a mapping")
        if set(state.keys()) != _STATE_KEYS:
            raise ValueError("RMSProp state must contain exactly 'square_avg'")
        square_avg = validated_vector(state["square_avg"], name="square_avg")
        if square_avg.shape != shape:
            raise ValueError("square_avg shape must match params")
        if np.any(square_avg < 0.0):
            raise ValueError("square_avg must be nonnegative")
        return square_avg


register_optimizer(RMSProp())
