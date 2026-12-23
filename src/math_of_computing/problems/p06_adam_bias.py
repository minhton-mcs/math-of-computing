"""P06: expectations of Adam's raw and bias-corrected first moments."""

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from math_of_computing.core import (
    AdversarialCase,
    CheckResult,
    InvariantResult,
    ProblemMetadata,
)
from math_of_computing.problems.registry import register_problem

_FIELDS = ("expected_m", "expected_m_corrected")
_TOLERANCE = 1e-12


def _finite_scalar(value: object, name: str) -> float:
    message = f"{name} must be a finite real number"
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(message)
    try:
        scalar = float(value)
    except OverflowError as error:
        raise ValueError(message) from error
    if not math.isfinite(scalar):
        raise ValueError(message)
    return scalar


@dataclass(frozen=True)
class StationaryGradientTask:
    """The first t gradients have a common finite mean, starting from m_0 = 0."""

    beta1: float
    t: int
    gradient_mean: float

    def __post_init__(self) -> None:
        if isinstance(self.t, bool) or not isinstance(self.t, (int, np.integer)) or self.t < 1:
            raise ValueError("t must be a positive integer number of updates")
        object.__setattr__(self, "t", int(self.t))
        object.__setattr__(self, "beta1", _finite_scalar(self.beta1, "beta1"))
        object.__setattr__(self, "gradient_mean", _finite_scalar(self.gradient_mean, "gradient_mean"))
        if not 0.0 <= self.beta1 < 1.0:
            raise ValueError("beta1 must be in [0, 1)")


@dataclass(frozen=True)
class _TwoStepGradientMeans:
    beta1: float
    gradient_means: tuple[float, float]
    t: int = field(default=2, init=False)


Task = StationaryGradientTask | _TwoStepGradientMeans


class P06AdamBias:
    metadata = ProblemMetadata(
        problem_id="P06",
        owner="B",
        kind="anchor",
        status="verified",
        title="Adam first-moment bias correction",
        dependency="Independent",
        optimizers=("adam",),
        landscapes=("stationary-gradient-sequence",),
        source="Lecturer PDF p. 6; Kingma and Ba (2015), Algorithm 1 and §3, arXiv:1412.6980",
        invariant_names=("uncorrected-expectation", "bias-corrected-mean"),
    )

    def generate(self, seed: int) -> StationaryGradientTask:
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        rng = np.random.default_rng(seed)
        t = int(seed) % self.metadata.regular_instances + 1
        # Separate the raw and corrected targets by at least 1e-6, even at t=50.
        beta_min = max(0.1, 1e-5 ** (1.0 / t))
        return StationaryGradientTask(
            beta1=float(rng.uniform(beta_min, 0.95)),
            t=t,
            gradient_mean=float(rng.choice([-1, 1]) * rng.uniform(0.1, 2.0)),
        )

    def reference_solution(self, task: Task) -> dict[str, float]:
        """Sum the geometric weights independently of the optimizer."""
        if isinstance(task, StationaryGradientTask):
            # Even the largest beta below one gives beta**t < exp(-64)
            # after 2**59 updates, so its complement rounds to one.
            steps = min(task.t, 2**59)
            weight = (
                -math.expm1(steps * math.log(task.beta1)) if task.beta1 > 0 else 1.0
            )
            return {
                "expected_m": weight * task.gradient_mean,
                "expected_m_corrected": task.gradient_mean,
            }
        if isinstance(task, _TwoStepGradientMeans):
            first, second = task.gradient_means
            beta = task.beta1
            weighted_sum = beta * first + second
            return {
                "expected_m": (1.0 - beta) * weighted_sum,
                "expected_m_corrected": weighted_sum / (1.0 + beta),
            }
        raise ValueError("unknown P06 task")

    def adversarial_cases(self) -> Sequence[AdversarialCase]:
        return (
            AdversarialCase(
                case_id="two-step-changing-mean",
                category="reasoning-breaking",
                task=_TwoStepGradientMeans(beta1=0.5, gradient_means=(2.0, 1.0)),
                rationale="Changing gradient means break the stationary-mean shortcut.",
            ),
            AdversarialCase(
                case_id="zero-momentum",
                category="degenerate",
                task=StationaryGradientTask(beta1=0.0, t=3, gradient_mean=-2.0),
                rationale="With no memory, the raw and corrected means both equal -2.",
            ),
            AdversarialCase(
                case_id="vanishing-bias",
                category="other",
                task=StationaryGradientTask(beta1=0.5, t=50, gradient_mean=1.0),
                rationale="The bias 2**-50 is smaller than the absolute tolerance.",
            ),
            AdversarialCase(
                case_id="near-one-first-step",
                category="ill-conditioned",
                task=StationaryGradientTask(beta1=0.999999, t=1, gradient_mean=3.0),
                rationale="A tiny first-step weight tests the exponent and correction denominator.",
            ),
        )

    def incorrect_submissions(self, task: Task) -> Sequence[dict[str, float]]:
        reference = self.reference_solution(task)
        raw, corrected = reference["expected_m"], reference["expected_m_corrected"]
        # The two common shortcuts are indistinguishable on the limiting cases.
        if abs(raw - corrected) <= _TOLERANCE:
            return tuple(
                {**reference, key: -value if abs(value) > 0.5 else value + 1.0}
                for key, value in reference.items()
            )
        return (
            {**reference, "expected_m": corrected},
            {**reference, "expected_m_corrected": raw},
        )

    def check(self, submission: Any, task: Task) -> CheckResult:
        started = time.perf_counter()
        if not isinstance(submission, Mapping):
            return self._invalid_submission(started, "submission must be a mapping")

        try:
            parsed = {key: _finite_scalar(submission.get(key), key) for key in _FIELDS}
        except ValueError as error:
            return self._invalid_submission(started, str(error))

        return self._check_expectations(parsed, task, started=started)

    def _check_expectations(
        self, submission: Mapping[str, float], task: Task, *, started: float
    ) -> CheckResult:
        expected = self.reference_solution(task)
        invariants = {}
        for name, key in zip(self.metadata.invariant_names, _FIELDS, strict=True):
            invariants[name] = InvariantResult(
                passed=abs(submission[key] - expected[key]) <= _TOLERANCE,
                expected=expected[key],
                actual=submission[key],
                tolerance=_TOLERANCE,
            )
        passed_count = sum(invariant.passed for invariant in invariants.values())
        return CheckResult(
            passed=passed_count == len(invariants),
            score=passed_count / len(invariants),
            invariants=invariants,
            runtime_seconds=time.perf_counter() - started,
        )

    def _invalid_submission(self, started: float, message: str) -> CheckResult:
        return CheckResult(
            passed=False,
            score=0.0,
            invariants={
                name: InvariantResult(passed=False, message=message)
                for name in self.metadata.invariant_names
            },
            runtime_seconds=time.perf_counter() - started,
        )


register_problem(P06AdamBias())
