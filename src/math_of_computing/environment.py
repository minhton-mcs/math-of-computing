"""Stateful environment built on the optimizer and landscape interfaces."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from math_of_computing.core import (
    EnvironmentState,
    EnvironmentTransition,
    HyperparameterAction,
    Landscape,
    Optimizer,
    OptimizerState,
    ProjectedLandscape,
    StepContext,
    validated_vector,
)

ContextFactory = Callable[[np.random.Generator, int], Any]


class OptimizationEnvironment:
    """Own optimizer state while exposing only iterate state to callers."""

    def __init__(
        self,
        optimizer: Optimizer,
        landscape: Landscape,
        context_factory: ContextFactory | None = None,
    ) -> None:
        self.optimizer = optimizer
        self.landscape = landscape
        self.context_factory = context_factory or (lambda _rng, _step: None)
        self._params = None
        self._optimizer_state: OptimizerState | None = None
        self._rng: np.random.Generator | None = None
        self._step = 0

    def reset(self, seed: int) -> EnvironmentState:
        params = validated_vector(self.landscape.initialize(seed))
        self._params = params
        self._optimizer_state = self.optimizer.initialize(params.copy())
        self._rng = np.random.default_rng(seed)
        self._step = 0
        return EnvironmentState(params=params, step=0)

    def step(
        self, action: HyperparameterAction | None = None
    ) -> EnvironmentTransition:
        if self._params is None or self._optimizer_state is None or self._rng is None:
            raise RuntimeError("reset(seed) must be called before step(action)")

        next_step = self._step + 1
        data = self.context_factory(self._rng, next_step)
        context = StepContext(step=next_step, data=data)

        def gradient_fn(params, frozen_data):
            return self.landscape.grad(params, frozen_data)

        result = self.optimizer.step(
            self._params.copy(),
            self._optimizer_state,
            gradient_fn,
            context,
            action,
        )
        params = result.params
        if isinstance(self.landscape, ProjectedLandscape):
            params = validated_vector(self.landscape.project(params), name="projected params")

        self._params = params
        self._optimizer_state = result.state
        self._step = next_step
        loss = float(self.landscape.loss(params, data))
        diagnostics = {**result.diagnostics, "optimizer_state": result.state}
        return EnvironmentTransition(
            state=EnvironmentState(params=params, step=next_step),
            loss=loss,
            diagnostics=diagnostics,
        )
