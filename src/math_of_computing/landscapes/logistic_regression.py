"""Seeded offline logistic-regression landscape draft."""

from typing import Any

from math_of_computing.core import FloatArray
from math_of_computing.landscapes._template import LandscapeTemplate


class LogisticRegressionLandscape(LandscapeTemplate):
    """Implement bundled/synthetic data, loss, gradient, and Hessian structure."""

    name = "logistic-regression"

    def hvp(
        self, params: FloatArray, vector: FloatArray, context: Any = None
    ) -> FloatArray:
        raise NotImplementedError
