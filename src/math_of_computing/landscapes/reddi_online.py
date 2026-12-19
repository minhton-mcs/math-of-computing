"""Published Reddi, Kale, and Kumar (2018) online counterexample landscape."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import numpy as np

from math_of_computing.core import (
    FloatArray,
    GradientCheckCase,
    StepContext,
    validated_vector,
)
from math_of_computing.landscapes.registry import register_landscape

ReddiMode = Literal["deterministic", "stochastic"]
_ALLOWED_MODES: frozenset[str] = frozenset({"deterministic", "stochastic"})


def _validate_positive_float(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive")
    return result


def _validate_step(value: Any, *, name: str = "step") -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    step = int(value)
    if step < 1:
        raise ValueError(f"{name} must be >= 1")
    return step


class ReddiOnlineLandscape:
    """1D convex online/stochastic counterexample from Reddi, Kale, and Kumar (2018).

    In deterministic mode (Theorems 1, 2, 6 and Section 5 online experiment):
        ``f_t(x) = c_value * x`` if ``t % period == 1`` else ``-negative_slope * x``
    over the feasible interval ``[-bound, bound]``.

    In stochastic mode (Theorem 3 and Section 5 stochastic experiment):
        ``f_t(x) = c_value * x`` with probability ``spike_prob``, else ``-negative_slope * x``.
    Use ``make_context_factory()`` with ``OptimizationEnvironment`` so each step's
    randomness is sampled and frozen once per step.
    """

    name = "reddi-online"

    def __init__(
        self,
        *,
        c_value: float = 3.0,
        negative_slope: float = 1.0,
        period: int = 3,
        bound: float = 1.0,
        mode: ReddiMode = "deterministic",
        spike_prob: float | None = None,
        init_value: float | None = None,
    ) -> None:
        if mode not in _ALLOWED_MODES:
            raise ValueError(f"mode must be one of {sorted(_ALLOWED_MODES)}, got {mode!r}")
        if isinstance(period, bool) or not isinstance(period, (int, np.integer)) or int(period) < 2:
            raise ValueError("period must be an integer >= 2")

        self.c_value = _validate_positive_float(c_value, name="c_value")
        self.negative_slope = _validate_positive_float(negative_slope, name="negative_slope")
        self.period = int(period)
        self.bound = _validate_positive_float(bound, name="bound")
        self.mode: ReddiMode = mode

        if mode == "stochastic":
            if spike_prob is None:
                raise ValueError("spike_prob is required when mode='stochastic'")
            prob = _validate_positive_float(spike_prob, name="spike_prob")
            if prob >= 1.0:
                raise ValueError("spike_prob must lie in (0, 1)")
            self.spike_prob: float | None = prob
        else:
            if spike_prob is not None:
                prob = _validate_positive_float(spike_prob, name="spike_prob")
                if prob >= 1.0:
                    raise ValueError("spike_prob must lie in (0, 1)")
                self.spike_prob = prob
            else:
                self.spike_prob = None

        if init_value is not None:
            if isinstance(init_value, bool) or not isinstance(
                init_value, (int, float, np.floating, np.integer)
            ):
                raise ValueError("init_value must be a real number when provided")
            val = float(init_value)
            if not math.isfinite(val) or abs(val) > self.bound:
                raise ValueError("init_value must be finite and within [-bound, bound]")
            self.init_value: float | None = val
        else:
            self.init_value = None

    @classmethod
    def theorem1(
        cls, *, c_value: float = 3.0, init_value: float | None = 1.0
    ) -> ReddiOnlineLandscape:
        """Theorem 1 (Section 3, p. 4): ``f_t(x) = C x`` for ``t mod 3 = 1``, else ``-x``."""
        return cls(
            c_value=c_value,
            negative_slope=1.0,
            period=3,
            bound=1.0,
            mode="deterministic",
            init_value=init_value,
        )

    @classmethod
    def theorem2(
        cls, *, c_value: int = 6, init_value: float | None = None
    ) -> ReddiOnlineLandscape:
        """Theorem 2 (Appendix B, p. 12): ``f_t(x) = C x`` for ``t mod C = 1``, else ``-x``."""
        if isinstance(c_value, bool) or not isinstance(c_value, (int, np.integer)):
            raise ValueError("c_value must be an even integer >= 2 for Theorem 2")
        c_int = int(c_value)
        if c_int < 2 or c_int % 2 != 0:
            raise ValueError("c_value must be an even integer >= 2 for Theorem 2")
        return cls(
            c_value=float(c_int),
            negative_slope=1.0,
            period=c_int,
            bound=1.0,
            mode="deterministic",
            init_value=init_value,
        )

    @classmethod
    def theorem3(
        cls,
        *,
        c_value: float = 100.0,
        delta: float = 0.1,
        init_value: float | None = 0.0,
    ) -> ReddiOnlineLandscape:
        """Theorem 3 (Appendix C, p. 14): stochastic ``C x`` w.p. ``(1+delta)/(C+1)``."""
        c_val = _validate_positive_float(c_value, name="c_value")
        d_val = _validate_positive_float(delta, name="delta")
        prob = (1.0 + d_val) / (c_val + 1.0)
        if not 0.0 < prob < 1.0:
            raise ValueError("delta must satisfy 0 < (1 + delta) / (c_value + 1) < 1")
        return cls(
            c_value=c_val,
            negative_slope=1.0,
            period=3,
            bound=1.0,
            mode="stochastic",
            spike_prob=prob,
            init_value=init_value,
        )

    @classmethod
    def synthetic_online(
        cls, *, init_value: float | None = None
    ) -> ReddiOnlineLandscape:
        """Section 5 (p. 6): ``1010 x`` for ``t mod 101 = 1``, else ``-10 x``."""
        return cls(
            c_value=1010.0,
            negative_slope=10.0,
            period=101,
            bound=1.0,
            mode="deterministic",
            init_value=init_value,
        )

    @classmethod
    def synthetic_stochastic(
        cls, *, init_value: float | None = None
    ) -> ReddiOnlineLandscape:
        """Section 5 (p. 7): ``1010 x`` with probability ``0.01``, else ``-10 x``."""
        return cls(
            c_value=1010.0,
            negative_slope=10.0,
            period=101,
            bound=1.0,
            mode="stochastic",
            spike_prob=0.01,
            init_value=init_value,
        )

    @classmethod
    def theorem6(
        cls, *, c_value: float = 3.0, eps: float = 1.0, init_value: float | None = 1.0
    ) -> ReddiOnlineLandscape:
        """Theorem 6 (Appendix F, p. 22): rescaled by ``sqrt(eps)``."""
        c_val = _validate_positive_float(c_value, name="c_value")
        eps_val = _validate_positive_float(eps, name="eps")
        scale = math.sqrt(eps_val)
        return cls(
            c_value=c_val * scale,
            negative_slope=scale,
            period=3,
            bound=1.0,
            mode="deterministic",
            init_value=init_value,
        )

    @property
    def expected_slope(self) -> float:
        """Mean slope per step across one full period (or expectation in stochastic mode)."""
        if self.mode == "stochastic":
            assert self.spike_prob is not None
            return self.spike_prob * self.c_value - (1.0 - self.spike_prob) * self.negative_slope
        return (self.c_value - (self.period - 1) * self.negative_slope) / self.period

    @property
    def optimal_point(self) -> FloatArray:
        """Unique minimizer in ``[-bound, bound]`` when ``expected_slope != 0``."""
        mean_slope = self.expected_slope
        if mean_slope > 0.0:
            return np.array([-self.bound], dtype=np.float64)
        if mean_slope < 0.0:
            return np.array([self.bound], dtype=np.float64)
        raise ValueError("expected_slope is zero; every point in [-bound, bound] is optimal")

    def make_context_factory(self) -> Callable[[np.random.Generator, int], dict[str, Any]]:
        """Return an environment context factory that freezes the per-step slope."""

        def _factory(rng: np.random.Generator, step: int) -> dict[str, Any]:
            step_int = _validate_step(step)
            if self.mode == "stochastic":
                assert self.spike_prob is not None
                is_spike = bool(rng.random() < self.spike_prob)
            else:
                is_spike = (step_int % self.period) == 1
            slope = self.c_value if is_spike else -self.negative_slope
            return {"step": step_int, "is_spike": is_spike, "slope": slope}

        return _factory

    def initialize(self, seed: int) -> FloatArray:
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be an integer")
        if self.init_value is not None:
            return np.array([self.init_value], dtype=np.float64)
        rng = np.random.default_rng(int(seed))
        return rng.uniform(-self.bound, self.bound, size=(1,)).astype(np.float64)

    def _validate_params(self, params: FloatArray) -> FloatArray:
        vector = validated_vector(params, name="params")
        if vector.shape != (1,):
            raise ValueError(
                f"ReddiOnlineLandscape expects shape (1,), got {vector.shape}"
            )
        return vector

    def _resolve_slope(self, context: Any) -> float:
        if context is None:
            return self.c_value
        if isinstance(context, StepContext):
            if context.data is not None:
                return self._resolve_slope(context.data)
            return self._resolve_slope(context.step)
        if isinstance(context, bool):
            raise ValueError("context cannot be a bool; pass an integer step or mapping")
        if isinstance(context, (int, np.integer)):
            step = _validate_step(context, name="context")
            return self.c_value if (step % self.period) == 1 else -self.negative_slope
        if isinstance(context, Mapping):
            if "slope" in context:
                slope_raw = context["slope"]
                if isinstance(slope_raw, bool) or not isinstance(
                    slope_raw, (int, float, np.floating, np.integer)
                ):
                    raise ValueError("context['slope'] must be a finite real number")
                slope = float(slope_raw)
                if not math.isfinite(slope):
                    raise ValueError("context['slope'] must be finite")
                return slope
            if "is_spike" in context:
                is_spike = context["is_spike"]
                if not isinstance(is_spike, (bool, np.bool_)):
                    raise ValueError("context['is_spike'] must be a boolean")
                return self.c_value if bool(is_spike) else -self.negative_slope
            if "step" in context:
                step = _validate_step(context["step"], name="context['step']")
                return self.c_value if (step % self.period) == 1 else -self.negative_slope
            raise ValueError(
                "mapping context must provide one of 'slope', 'is_spike', or 'step'"
            )
        raise ValueError(f"unsupported ReddiOnlineLandscape context: {type(context)!r}")

    def loss(self, params: FloatArray, context: Any = None) -> float:
        x = self._validate_params(params)
        slope = self._resolve_slope(context)
        return float(slope * x[0])

    def grad(self, params: FloatArray, context: Any = None) -> FloatArray:
        self._validate_params(params)
        slope = self._resolve_slope(context)
        return np.array([slope], dtype=np.float64)

    def project(self, params: FloatArray) -> FloatArray:
        x = self._validate_params(params)
        return np.clip(x, -self.bound, self.bound).astype(np.float64)

    def gradient_check_cases(self) -> Sequence[GradientCheckCase]:
        return (
            GradientCheckCase(
                case_id="spike-step-interior",
                params=np.array([0.25], dtype=np.float64),
                context=1,
            ),
            GradientCheckCase(
                case_id="negative-step-interior",
                params=np.array([-0.5], dtype=np.float64),
                context=2,
            ),
            GradientCheckCase(
                case_id="negative-step-boundary",
                params=np.array([self.bound], dtype=np.float64),
                context=self.period,
            ),
            GradientCheckCase(
                case_id="default-context-none",
                params=np.array([0.0], dtype=np.float64),
                context=None,
            ),
        )


register_landscape(ReddiOnlineLandscape())
