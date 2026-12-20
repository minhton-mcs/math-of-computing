"""Generalized (chained) Rosenbrock landscape (Work package E).

For ``x`` in R^n, n >= 2, with ``a = 1`` and ``b = 100`` by default::

    f(x) = sum_{i=0}^{n-2} [ b (x_{i+1} - x_i^2)^2 + (a - x_i)^2 ]

With ``a = 1`` the global minimizer is ``x* = (1, ..., 1)`` with ``f(x*) = 0``;
for ``n = 2`` and general ``a`` it is ``(a, a^2)``. For ``n >= 4`` the chained form also has a
non-global stationary point near ``x_0 = -1`` (Kok & Sandrock 2009); problems
that rely on a unique minimizer must state ``n`` explicitly.

Optional stochastic context
---------------------------
``context`` is either ``None`` (deterministic) or a float64 vector ``xi`` of
shape ``(n,)``. It defines the sampled loss ``f(x) + xi . x``, whose gradient
is ``grad f(x) + xi``. With zero-mean ``xi`` this is an unbiased stochastic
gradient, and loss and gradient stay consistent so the central-difference
contract still applies. The Hessian does not depend on ``xi``.

Derivatives (handwritten, per chained term ``i``), with ``r_i = x_{i+1} - x_i^2``::

    d/dx_i      : -4 b x_i r_i - 2 (a - x_i)
    d/dx_{i+1}  :  2 b r_i
    H_{i,i}     += 12 b x_i^2 - 4 b x_{i+1} + 2
    H_{i,i+1}    = H_{i+1,i} = -4 b x_i
    H_{i+1,i+1} += 2 b
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from math_of_computing.core import FloatArray, GradientCheckCase, validated_vector
from math_of_computing.landscapes.registry import register_landscape

_CLASSIC_START = (-1.2, 1.0)


class RosenbrockLandscape:
    """Chained Rosenbrock with analytic gradient, Hessian and HVP."""

    name = "rosenbrock"

    def __init__(
        self,
        dim: int = 2,
        a: float = 1.0,
        b: float = 100.0,
        init_scale: float = 0.1,
    ) -> None:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 2:
            raise ValueError("dim must be an integer >= 2")
        for label, value in (("a", a), ("b", b), ("init_scale", init_scale)):
            if not math.isfinite(float(value)):
                raise ValueError(f"{label} must be finite")
        if b <= 0:
            raise ValueError("b must be positive")
        if init_scale < 0:
            raise ValueError("init_scale must be non-negative")
        self.dim = dim
        self.a = float(a)
        self.b = float(b)
        self.init_scale = float(init_scale)

    # ------------------------------------------------------------------ helpers
    def _params(self, params: Any) -> FloatArray:
        x = validated_vector(params)
        if x.shape != (self.dim,):
            raise ValueError(f"params must have shape ({self.dim},)")
        return x

    def _noise(self, context: Any) -> FloatArray | None:
        if context is None:
            return None
        xi = validated_vector(context, name="context")
        if xi.shape != (self.dim,):
            raise ValueError(f"context noise must have shape ({self.dim},)")
        return xi

    @property
    def minimizer(self) -> FloatArray:
        """Global minimizer of the deterministic loss (closed form for a = 1 or n = 2)."""
        if self.dim == 2:
            return np.array([self.a, self.a**2], dtype=np.float64)
        if self.a == 1.0:
            return np.ones(self.dim, dtype=np.float64)
        raise ValueError("no closed-form minimizer for a != 1 when dim > 2")

    # ---------------------------------------------------------------- interface
    def initialize(self, seed: int) -> FloatArray:
        """Classic start (-1.2, 1, -1.2, 1, ...) plus seeded Gaussian jitter."""
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be an integer")
        base = np.resize(np.array(_CLASSIC_START, dtype=np.float64), self.dim)
        rng = np.random.default_rng(int(seed))
        return base + self.init_scale * rng.standard_normal(self.dim)

    def loss(self, params: FloatArray, context: Any = None) -> float:
        x = self._params(params)
        head, tail = x[:-1], x[1:]
        residual = tail - head**2
        value = float(np.sum(self.b * residual**2 + (self.a - head) ** 2))
        xi = self._noise(context)
        if xi is not None:
            value += float(xi @ x)
        return value

    def grad(self, params: FloatArray, context: Any = None) -> FloatArray:
        x = self._params(params)
        head, tail = x[:-1], x[1:]
        residual = tail - head**2
        gradient = np.zeros_like(x)
        gradient[:-1] += -4.0 * self.b * head * residual - 2.0 * (self.a - head)
        gradient[1:] += 2.0 * self.b * residual
        xi = self._noise(context)
        if xi is not None:
            gradient += xi
        return gradient

    def hessian(self, params: FloatArray, context: Any = None) -> FloatArray:
        """Dense tridiagonal Hessian; independent of the stochastic context."""
        x = self._params(params)
        self._noise(context)
        head, tail = x[:-1], x[1:]
        diagonal = np.zeros_like(x)
        diagonal[:-1] += 12.0 * self.b * head**2 - 4.0 * self.b * tail + 2.0
        diagonal[1:] += 2.0 * self.b
        off = -4.0 * self.b * head
        return np.diag(diagonal) + np.diag(off, 1) + np.diag(off, -1)

    def hvp(
        self, params: FloatArray, vector: FloatArray, context: Any = None
    ) -> FloatArray:
        """Matrix-free Hessian-vector product using the tridiagonal structure."""
        x = self._params(params)
        v = validated_vector(vector, name="vector")
        if v.shape != x.shape:
            raise ValueError("vector shape must match params")
        self._noise(context)
        head, tail = x[:-1], x[1:]
        diagonal = np.zeros_like(x)
        diagonal[:-1] += 12.0 * self.b * head**2 - 4.0 * self.b * tail + 2.0
        diagonal[1:] += 2.0 * self.b
        off = -4.0 * self.b * head
        result = diagonal * v
        result[:-1] += off * v[1:]
        result[1:] += off * v[:-1]
        return result

    def gradient_check_cases(self) -> Sequence[GradientCheckCase]:
        rng = np.random.default_rng(20261219)
        n = self.dim
        return (
            GradientCheckCase("classic-start", self.initialize(0)),
            GradientCheckCase("near-minimizer", np.linspace(0.9, 1.1, n)),
            GradientCheckCase(
                "random-wide", rng.uniform(-2.0, 2.0, size=n).astype(np.float64)
            ),
            GradientCheckCase(
                "stochastic-context",
                rng.uniform(-1.5, 1.5, size=n).astype(np.float64),
                context=rng.standard_normal(n).astype(np.float64),
            ),
        )


register_landscape(RosenbrockLandscape())
