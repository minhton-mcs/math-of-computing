"""Small shared interfaces for independently owned project modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
OptimizerState = Mapping[str, Any]
HyperparameterAction = Mapping[str, float]
GradientFn = Callable[[FloatArray, Any], FloatArray]
ProblemKind = Literal["anchor", "extension"]
ProblemStatus = Literal["draft", "implemented", "verified"]
AdversarialCategory = Literal[
    "degenerate", "ill-conditioned", "reasoning-breaking", "other"
]


def validated_vector(value: Any, *, name: str = "params") -> FloatArray:
    """Return a defensive copy after enforcing the shared vector contract."""
    array = np.asarray(value)
    if array.dtype != np.float64:
        raise ValueError(f"{name} must have dtype float64")
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional vector")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array.copy()


@dataclass(frozen=True)
class StepContext:
    """One-based step number and data frozen for the whole optimizer step."""

    step: int
    data: Any = None

    def __post_init__(self) -> None:
        if self.step < 1:
            raise ValueError("step numbering starts at 1")


@dataclass(frozen=True)
class StepResult:
    params: FloatArray
    state: OptimizerState
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "params", validated_vector(self.params))


@dataclass(frozen=True)
class InvariantResult:
    passed: bool
    expected: Any = None
    actual: Any = None
    tolerance: float | None = None
    message: str = ""

    def __post_init__(self) -> None:
        if self.tolerance is not None and self.tolerance < 0:
            raise ValueError("tolerance must be non-negative")


@dataclass(frozen=True)
class CheckResult:
    passed: bool
    score: float
    invariants: Mapping[str, InvariantResult]
    case_id: str = ""
    runtime_seconds: float = 0.0
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not np.isfinite(self.score) or not 0.0 <= self.score <= 1.0:
            raise ValueError("score must be finite and in [0, 1]")
        if not np.isfinite(self.runtime_seconds) or self.runtime_seconds < 0:
            raise ValueError("runtime_seconds must be finite and non-negative")


@dataclass(frozen=True)
class AdversarialCase:
    case_id: str
    category: AdversarialCategory
    task: Any
    rationale: str


@dataclass(frozen=True)
class GradientCheckCase:
    case_id: str
    params: FloatArray
    context: Any = None
    step_size: float = 1e-5

    def __post_init__(self) -> None:
        object.__setattr__(self, "params", validated_vector(self.params))
        if not np.isfinite(self.step_size) or self.step_size <= 0:
            raise ValueError("step_size must be finite and positive")


@dataclass(frozen=True)
class ProblemMetadata:
    problem_id: str
    owner: Literal["A", "B", "C", "D", "E"]
    kind: ProblemKind
    status: ProblemStatus
    title: str
    dependency: str
    optimizers: tuple[str, ...]
    landscapes: tuple[str, ...]
    source: str
    invariant_names: tuple[str, ...]
    regular_instances: int = 50


@dataclass(frozen=True)
class EnvironmentState:
    params: FloatArray
    step: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "params", validated_vector(self.params))
        if self.step < 0:
            raise ValueError("environment step cannot be negative")


@dataclass(frozen=True)
class EnvironmentTransition:
    state: EnvironmentState
    loss: float
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not np.isfinite(self.loss):
            raise ValueError("environment loss must be finite")


@dataclass(frozen=True)
class ExperimentResult:
    problem_id: str
    seed: int
    configuration: Mapping[str, Any]
    metrics: Mapping[str, Any]
    runtime_seconds: float


@runtime_checkable
class Optimizer(Protocol):
    name: str

    def initialize(self, params: FloatArray) -> OptimizerState: ...

    def step(
        self,
        params: FloatArray,
        state: OptimizerState,
        gradient_fn: GradientFn,
        context: StepContext,
        action: HyperparameterAction | None = None,
    ) -> StepResult: ...


@runtime_checkable
class Landscape(Protocol):
    name: str

    def initialize(self, seed: int) -> FloatArray: ...

    def loss(self, params: FloatArray, context: Any = None) -> float: ...

    def grad(self, params: FloatArray, context: Any = None) -> FloatArray: ...

    def gradient_check_cases(self) -> Sequence[GradientCheckCase]: ...


@runtime_checkable
class HvpLandscape(Landscape, Protocol):
    def hvp(
        self, params: FloatArray, vector: FloatArray, context: Any = None
    ) -> FloatArray: ...


@runtime_checkable
class ProjectedLandscape(Landscape, Protocol):
    def project(self, params: FloatArray) -> FloatArray: ...


@runtime_checkable
class Problem(Protocol):
    metadata: ProblemMetadata

    def generate(self, seed: int) -> Any: ...

    def reference_solution(self, task: Any) -> Any: ...

    def adversarial_cases(self) -> Sequence[AdversarialCase]: ...

    def incorrect_submissions(self, task: Any) -> Sequence[Any]: ...

    def check(self, submission: Any, task: Any) -> CheckResult: ...


@runtime_checkable
class Experiment(Protocol):
    problem_id: str

    def run(self, seed: int) -> ExperimentResult: ...
