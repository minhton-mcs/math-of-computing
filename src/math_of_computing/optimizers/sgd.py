"""Plain stochastic gradient descent (Work package E).

Update rule, with step ``t = context.step`` starting at 1::

    g_t     = gradient_fn(x_t, context.data)
    x_(t+1) = x_t - eta_t * g_t

SGD is stateless: it keeps no momentum or moment buffers, so the state is an
empty mapping. Its gradient is stochastic only through the frozen per-step
context supplied by the environment (``docs/INTERFACES.md``). The step size
``eta_t`` is the constructor ``learning_rate`` unless the per-step ``action``
overrides it with a ``learning_rate`` entry, which is how step-size schedules
are expressed without hidden optimizer state.
"""

from __future__ import annotations

import math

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


def _validated_learning_rate(value: object) -> float:
    if isinstance(value, bool):
        raise ValueError("learning_rate must be a real number")
    try:
        rate = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise ValueError("learning_rate must be a real number") from error
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError("learning_rate must be finite and positive")
    return rate


class SGD:
    """Stateless SGD adapter: ``x <- x - eta * g(x; context)``."""

    name = "sgd"

    def __init__(self, learning_rate: float = 1e-3) -> None:
        self.learning_rate = _validated_learning_rate(learning_rate)

    def initialize(self, params: FloatArray) -> OptimizerState:
        validated_vector(params)
        return {}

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
        if state:
            raise ValueError("SGD is stateless; state must be empty")

        learning_rate = self.learning_rate
        if action:
            unknown = set(action) - _ALLOWED_ACTIONS
            if unknown:
                raise ValueError(f"unsupported SGD action keys: {sorted(unknown)}")
            if "learning_rate" in action:
                learning_rate = _validated_learning_rate(action["learning_rate"])

        gradient = validated_vector(
            gradient_fn(params.copy(), context.data), name="gradient"
        )
        if gradient.shape != params.shape:
            raise ValueError("gradient shape must match params")

        with np.errstate(over="ignore", invalid="ignore"):
            new_params = params - learning_rate * gradient
        if not np.all(np.isfinite(new_params)):
            raise ValueError("SGD update produced non-finite parameters")
        return StepResult(
            params=new_params,
            state={},
            diagnostics={
                "step": context.step,
                "learning_rate": learning_rate,
                "gradient_norm": float(np.linalg.norm(gradient)),
            },
        )


register_optimizer(SGD())
