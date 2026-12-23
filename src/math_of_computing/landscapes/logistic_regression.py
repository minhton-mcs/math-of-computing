"""Full-batch binary logistic regression with mean negative log-likelihood."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from math_of_computing.core import FloatArray, GradientCheckCase, validated_vector
from math_of_computing.landscapes.registry import register_landscape


class LogisticRegressionLandscape:
    """Pack one weight per feature followed by the intercept."""

    name = "logistic-regression"

    def __init__(self, features: FloatArray, labels: FloatArray) -> None:
        x = np.asarray(features)
        y = np.asarray(labels)
        if x.ndim != 2 or 0 in x.shape:
            raise ValueError("features must be a nonempty two-dimensional matrix")
        if y.shape != (x.shape[0],):
            raise ValueError("labels must be a vector with one entry per feature row")
        if x.dtype.kind not in "biuf" or y.dtype.kind not in "biuf":
            raise ValueError("features and labels must be real numeric arrays")
        with np.errstate(over="ignore", invalid="ignore"):
            x = x.astype(np.float64)
        if not np.all(np.isfinite(x)):
            raise ValueError("features must be finite in float64")
        if not np.all((y == 0) | (y == 1)):
            raise ValueError("labels must be binary (0 or 1)")
        self._features = x
        self._labels = y.astype(np.float64)
        self._param_shape = (x.shape[1] + 1,)

    def _checked_params(self, params: FloatArray, name: str = "params") -> FloatArray:
        value = validated_vector(params, name=name)
        if value.shape != self._param_shape:
            raise ValueError(f"{name} must have shape {self._param_shape}")
        return value

    def initialize(self, seed: int) -> FloatArray:
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        return np.zeros(self._param_shape, dtype=np.float64)

    def loss(self, params: FloatArray, context: Any = None) -> float:
        value = float(self._loss(self._checked_params(params)))
        if not np.isfinite(value):
            raise ValueError("loss must be finite")
        return value

    def grad(self, params: FloatArray, context: Any = None) -> FloatArray:
        return self._checked_params(self._grad(self._checked_params(params)), "gradient")

    def gradient_check_cases(self) -> Sequence[GradientCheckCase]:
        p = self._param_shape[0]

        return (
            GradientCheckCase(
                case_id="zero-parameters",
                params=np.zeros(p, dtype=np.float64),
            ),
            GradientCheckCase(
                case_id="mixed-parameters",
                params=np.linspace(-0.3, 0.2, p),
            ),
        )

    def _logits(self, params: FloatArray) -> FloatArray:
        return self._features @ params[:-1] + params[-1]

    def _loss(self, params: FloatArray) -> float:
        # For y=1 use softplus(-z), for y=0 use softplus(z). No log of rounded probabilities.
        signed_logits = (1.0 - 2.0 * self._labels) * self._logits(params)
        return float(np.mean(np.logaddexp(0.0, signed_logits)))

    def _forward(self, params: FloatArray) -> FloatArray:
        logits = self._logits(params)
        # The log-sigmoid is nonpositive, so exponentiating it cannot overflow.
        return np.exp(-np.logaddexp(0.0, -logits))

    def _grad(self, params: FloatArray) -> FloatArray:
        residual = self._forward(params) - self._labels
        weights = self._features.T @ residual / residual.size
        return np.concatenate((weights, [residual.mean()]))


register_landscape(
    LogisticRegressionLandscape(
        features=np.array([[2.0, 0.0], [0.0, 1.0], [1.0, -1.0], [0.0, 0.0]]),
        labels=np.array([1.0, 0.0, 1.0, 1.0]),
    )
)
