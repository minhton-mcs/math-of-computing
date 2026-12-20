"""AdaGrad with a diagonal accumulator of squared gradients."""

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


def _checked_buffers(state: OptimizerState, shape: tuple[int, ...]) -> dict[str, FloatArray]:
    if "sum_squares" not in state:
        raise ValueError("state is missing sum_squares")
    sum_squares = validated_vector(state["sum_squares"], name="sum_squares")
    if sum_squares.shape != shape:
        raise ValueError("sum_squares shape must match params")
    if np.any(sum_squares < 0.0):
        raise ValueError("sum_squares must be non-negative")
    return {"sum_squares": sum_squares}


class AdaGrad:
    name = "adagrad"

    def __init__(
        self,
        *,
        learning_rate: float = 1e-2,
        eps: float = 1e-8,
    ) -> None:
        self.learning_rate = _positive_scalar(learning_rate, "learning_rate")
        self.eps = _positive_scalar(eps, "eps")

    def initialize(self, params: FloatArray) -> OptimizerState:
        x = validated_vector(params)
        return {"sum_squares": np.zeros_like(x), "step": 0}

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
        """Compute the AdaGrad iterate and return the new `sum_squares` buffer."""
        sum_squares = buffers["sum_squares"] + np.square(gradient)
        direction = gradient / (np.sqrt(sum_squares) + self.eps)
        return params - learning_rate * direction, {"sum_squares": sum_squares}


register_optimizer(AdaGrad())
