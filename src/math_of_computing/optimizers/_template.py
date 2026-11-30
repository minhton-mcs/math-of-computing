"""Non-registered optimizer shape; copy a named scaffold before filling it."""

from math_of_computing.core import (
    FloatArray,
    GradientFn,
    HyperparameterAction,
    OptimizerState,
    StepContext,
    StepResult,
)


class OptimizerTemplate:
    name = "replace-me"

    def initialize(self, params: FloatArray) -> OptimizerState:
        raise NotImplementedError

    def step(
        self,
        params: FloatArray,
        state: OptimizerState,
        gradient_fn: GradientFn,
        context: StepContext,
        action: HyperparameterAction | None = None,
    ) -> StepResult:
        raise NotImplementedError
