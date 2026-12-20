"""Adam with bias-corrected first and second moments."""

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


def _finite_scalar(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite real number")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be a finite real number") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def _positive_scalar(value: object, name: str) -> float:
    result = _finite_scalar(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _unit_decay(value: object, name: str) -> float:
    result = _finite_scalar(value, name)
    if not 0.0 <= result < 1.0:
        raise ValueError(f"{name} must be in [0, 1)")
    return result


def _checked_buffers(state: OptimizerState, shape: tuple[int, ...]) -> dict[str, FloatArray]:
    buffers = {}
    for name in ("m", "v"):
        if name not in state:
            raise ValueError(f"state is missing {name}")
        buffer = validated_vector(state[name], name=name)
        if buffer.shape != shape:
            raise ValueError(f"{name} shape must match params")
        buffers[name] = buffer
    if np.any(buffers["v"] < 0.0):
        raise ValueError("v must be non-negative")
    return buffers


class Adam:
    name = "adam"

    def __init__(
        self,
        *,
        learning_rate: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.learning_rate = _positive_scalar(learning_rate, "learning_rate")
        self.beta1 = _unit_decay(beta1, "beta1")
        self.beta2 = _unit_decay(beta2, "beta2")
        self.eps = _positive_scalar(eps, "eps")

    def initialize(self, params: FloatArray) -> OptimizerState:
        x = validated_vector(params)
        return {"m": np.zeros_like(x), "v": np.zeros_like(x), "step": 0}

    def step(
        self,
        params: FloatArray,
        state: OptimizerState,
        gradient_fn: GradientFn,
        context: StepContext,
        action: HyperparameterAction | None = None,
    ) -> StepResult:
        x = validated_vector(params)
        if not isinstance(context, StepContext) or isinstance(context.step, bool) or not (
            isinstance(context.step, (int, np.integer)) and context.step >= 1
        ):
            raise ValueError("context must be a StepContext with a positive integer step")
        if not isinstance(state, Mapping):
            raise ValueError("state must be a mapping")
        previous_step = state.get("step")
        if isinstance(previous_step, bool) or not isinstance(
            previous_step, (int, np.integer)
        ):
            raise ValueError("state must contain an integer step")
        if previous_step < 0 or int(previous_step) + 1 != context.step:
            raise ValueError("context.step must follow the state step")
        buffers = _checked_buffers(state, x.shape)

        rate = self.learning_rate
        if action is not None:
            if not isinstance(action, Mapping):
                raise ValueError("action must be a mapping")
            if action.keys() - {"learning_rate"}:
                raise ValueError("only the learning_rate action is supported")
            rate = _positive_scalar(action.get("learning_rate", rate), "learning_rate")

        gradient = validated_vector(gradient_fn(x.copy(), context.data), name="gradient")
        if gradient.shape != x.shape:
            raise ValueError("gradient shape must match params")

        new_params, new_buffers = self._update(x, gradient, buffers, rate, context.step)
        result = StepResult(
            params=new_params,
            state={**_checked_buffers(new_buffers, x.shape), "step": int(context.step)},
            diagnostics={"step": int(context.step), "learning_rate": rate},
        )
        if result.params.shape != x.shape:
            raise ValueError("updated params shape must match input params")
        return result

    def _update(
        self,
        params: FloatArray,
        gradient: FloatArray,
        buffers: dict[str, FloatArray],
        learning_rate: float,
        step: int,
    ) -> tuple[FloatArray, dict[str, FloatArray]]:
        """Compute the bias-corrected Adam iterate and return the raw `m` and `v` buffers."""
        m, v = buffers["m"], buffers["v"]
        m_next = self.beta1 * m + (1 - self.beta1) * gradient
        v_next = self.beta2 * v + (1 - self.beta2) * np.square(gradient)
        m_corrected = m_next / (1 - self.beta1**step)
        v_corrected = v_next / (1 - self.beta2**step)
        next_params = params - learning_rate * m_corrected / (np.sqrt(v_corrected) + self.eps)
        return next_params, {"m": m_next, "v": v_next}


register_optimizer(Adam())
