"""Seeded offline logistic-regression landscape draft."""

from typing import Any

from optimizer_arena.core import FloatArray
from optimizer_arena.landscapes._template import LandscapeTemplate


class LogisticRegressionLandscape(LandscapeTemplate):
    """Implement bundled/synthetic data, loss, gradient, and Hessian structure."""

    name = "logistic-regression"

    def hvp(
        self, params: FloatArray, vector: FloatArray, context: Any = None
    ) -> FloatArray:
        raise NotImplementedError
