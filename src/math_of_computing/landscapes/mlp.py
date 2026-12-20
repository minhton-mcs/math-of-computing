"""Small bias-free tanh MLP landscape (Work package D).

Model, data and loss
--------------------
For inputs ``x_i`` in R^d (rows of ``inputs``, ``i = 1..n``), hidden width
``m`` and scalar targets ``y_i``::

    a_ij = w_j . x_i                       (pre-activation)
    t_ij = tanh(a_ij),  s_ij = 1 - t_ij^2   (activation and its derivative)
    f_i  = sum_j v_j t_ij                   (network output)
    r_i  = f_i - y_i                        (residual)
    L    = (1 / (2 n)) sum_i r_i^2          (half mean squared error)

The default configuration is the P17 anchor network: ``d = 1``, ``m = 4``,
33 equally spaced inputs on ``[-1, 1]`` and ``y = sin(3 x)``.

Flat parameter packing
----------------------
``params`` has length ``m (d + 1)``::

    params[: m * d]  -> W, shape (m, d), row j is w_j (row-major)
    params[m * d :]  -> v, shape (m,)

For ``d = 1, m = 4`` this is ``(w_1, ..., w_4, v_1, ..., v_4)``; for ``m = 1``
it is ``(w, v)``.

Handwritten derivatives
-----------------------
Gradient (chain rule)::

    dL/dv_j = (1/n) sum_i r_i t_ij
    dL/dw_j = (1/n) sum_i r_i v_j s_ij x_i

Hessian (Gauss-Newton term plus residual-weighted output curvature)::

    H = (1/n) sum_i [ J_i J_i^T + r_i grad^2 f_i ],
    J_i = (d f_i/d w_j = v_j s_ij x_i,  d f_i/d v_j = t_ij)
    d^2 f_i / d v_j d v_k = 0
    d^2 f_i / d v_j d w_k = delta_jk s_ij x_i
    d^2 f_i / d w_j d w_k = delta_jk (-2 v_j t_ij s_ij) x_i x_i^T

``hvp`` never forms ``H``: it applies the R-operator (directional derivative of
the gradient along ``(U, u)``) to the backward pass. ``hessian`` assembles the
dense matrix from the explicit second derivatives above. The two use separate
code paths so each can check the other.

The landscape is full-batch and deterministic: ``context`` must be ``None``.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from math_of_computing.core import FloatArray, GradientCheckCase, validated_vector
from math_of_computing.landscapes.registry import register_landscape

_DEFAULT_POINTS = 33
_DEFAULT_WIDTH = 4


def _default_inputs() -> FloatArray:
    return np.linspace(-1.0, 1.0, _DEFAULT_POINTS)[:, None]


class MlpLandscape:
    """Bias-free one-hidden-layer tanh network with handwritten gradient and HVP."""

    name = "mlp"

    def __init__(
        self,
        inputs: Any = None,
        targets: Any = None,
        hidden_width: int = _DEFAULT_WIDTH,
        init_scale: float = 0.1,
    ) -> None:
        if inputs is None:
            inputs = _default_inputs()
        x = np.asarray(inputs)
        if x.dtype != np.float64 or x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1:
            raise ValueError("inputs must be a non-empty float64 array of shape (n, d)")
        if not np.all(np.isfinite(x)):
            raise ValueError("inputs must be finite")
        if targets is None:
            if x.shape[1] != 1:
                raise ValueError("default targets sin(3x) need one-dimensional inputs")
            targets = np.sin(3.0 * x[:, 0])
        y = validated_vector(targets, name="targets")
        if y.shape != (x.shape[0],):
            raise ValueError("targets must have shape (n,)")
        if (
            isinstance(hidden_width, bool)
            or not isinstance(hidden_width, (int, np.integer))
            or hidden_width < 1
        ):
            raise ValueError("hidden_width must be a positive integer")
        if not math.isfinite(float(init_scale)) or init_scale < 0:
            raise ValueError("init_scale must be finite and non-negative")
        self.inputs = x.copy()
        self.targets = y
        self.hidden_width = int(hidden_width)
        self.input_dim = int(x.shape[1])
        self.num_samples = int(x.shape[0])
        self.num_params = self.hidden_width * (self.input_dim + 1)
        self.init_scale = float(init_scale)

    # ------------------------------------------------------------------ helpers
    def unpack(self, params: Any) -> tuple[FloatArray, FloatArray]:
        """Return copies ``(W, v)`` with shapes ``(m, d)`` and ``(m,)``."""
        theta = self._params(params)
        split = self.hidden_width * self.input_dim
        return theta[:split].reshape(self.hidden_width, self.input_dim), theta[split:]

    def pack(self, weights: Any, output_weights: Any) -> FloatArray:
        """Inverse of ``unpack``."""
        w = np.asarray(weights, dtype=np.float64)
        v = np.asarray(output_weights, dtype=np.float64)
        if w.shape != (self.hidden_width, self.input_dim) or v.shape != (self.hidden_width,):
            raise ValueError("weights must have shape (m, d) and output weights (m,)")
        return validated_vector(np.concatenate([w.ravel(), v]))

    def predict(self, params: FloatArray) -> FloatArray:
        """Network outputs ``f_i`` for every training input."""
        w, v = self.unpack(params)
        return np.tanh(self.inputs @ w.T) @ v

    def _params(self, params: Any) -> FloatArray:
        theta = validated_vector(params)
        if theta.shape != (self.num_params,):
            raise ValueError(f"params must have shape ({self.num_params},)")
        return theta

    @staticmethod
    def _require_no_context(context: Any) -> None:
        if context is not None:
            raise ValueError("the MLP landscape is full-batch; context must be None")

    def _forward(
        self, params: Any
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
        w, v = self.unpack(params)
        t = np.tanh(self.inputs @ w.T)  # (n, m)
        s = 1.0 - t * t
        residual = t @ v - self.targets
        return w, v, t, s, residual

    # ---------------------------------------------------------------- interface
    def initialize(self, seed: int) -> FloatArray:
        """``default_rng(seed).normal(0, init_scale, m (d + 1))``."""
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be an integer")
        rng = np.random.default_rng(int(seed))
        return rng.normal(0.0, self.init_scale, self.num_params)

    def loss(self, params: FloatArray, context: Any = None) -> float:
        self._require_no_context(context)
        *_, residual = self._forward(params)
        return float(0.5 * np.mean(residual * residual))

    def grad(self, params: FloatArray, context: Any = None) -> FloatArray:
        self._require_no_context(context)
        _, v, t, s, residual = self._forward(params)
        n = self.num_samples
        grad_v = t.T @ residual / n
        grad_w = ((residual[:, None] * s) * v[None, :]).T @ self.inputs / n
        return np.concatenate([grad_w.ravel(), grad_v])

    def hvp(
        self, params: FloatArray, vector: FloatArray, context: Any = None
    ) -> FloatArray:
        """Exact ``H @ vector`` by the R-operator on the backward pass."""
        self._require_no_context(context)
        direction = validated_vector(vector, name="vector")
        if direction.shape != (self.num_params,):
            raise ValueError("vector shape must match params")
        _, v, t, s, residual = self._forward(params)
        dir_w, dir_v = self.unpack(direction)
        x, n = self.inputs, self.num_samples

        r_a = x @ dir_w.T  # R{a_ij} = U_j . x_i
        r_t = s * r_a  # R{t_ij}
        r_s = -2.0 * t * r_t  # R{s_ij}
        r_res = t @ dir_v + r_t @ v  # R{r_i} = R{f_i}

        hv_v = (t.T @ r_res + r_t.T @ residual) / n
        coeff = (
            r_res[:, None] * s * v[None, :]
            + residual[:, None] * s * dir_v[None, :]
            + residual[:, None] * r_s * v[None, :]
        )
        hv_w = coeff.T @ x / n
        return np.concatenate([hv_w.ravel(), hv_v])

    def hessian(self, params: FloatArray, context: Any = None) -> FloatArray:
        """Dense Hessian from the explicit second derivatives in the module docstring."""
        self._require_no_context(context)
        _, v, t, s, residual = self._forward(params)
        m, d, n, x = self.hidden_width, self.input_dim, self.num_samples, self.inputs
        split = m * d

        jac = np.empty((n, self.num_params))
        # d f_i / d w_j = v_j s_ij x_i, flattened row-major like the packing
        jac[:, :split] = ((s * v[None, :])[:, :, None] * x[:, None, :]).reshape(n, split)
        jac[:, split:] = t
        hessian = jac.T @ jac / n

        weighted_s = (residual[:, None] * s).T @ x / n  # (m, d): (1/n) sum_i r_i s_ij x_i
        curvature = -2.0 * v[None, :] * t * s * residual[:, None] / n  # (n, m)
        for j in range(m):
            rows = slice(j * d, (j + 1) * d)
            hessian[rows, split + j] += weighted_s[j]
            hessian[split + j, rows] += weighted_s[j]
            hessian[rows, rows] += (x * curvature[:, j : j + 1]).T @ x
        return hessian

    def gradient_check_cases(self) -> Sequence[GradientCheckCase]:
        rng = np.random.default_rng(20261219)
        p = self.num_params
        return (
            GradientCheckCase("seeded-init", self.initialize(0)),
            GradientCheckCase("unit-scale", rng.normal(0.0, 1.0, p)),
            GradientCheckCase("saturated-units", rng.uniform(-3.0, 3.0, p)),
            GradientCheckCase("origin-saddle", np.zeros(p)),
        )


register_landscape(MlpLandscape())
