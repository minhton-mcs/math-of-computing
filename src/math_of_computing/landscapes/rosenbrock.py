"""Rosenbrock landscape draft."""

from typing import Any

from math_of_computing.core import FloatArray
from math_of_computing.landscapes._template import LandscapeTemplate


class RosenbrockLandscape(LandscapeTemplate):
    """Implement the loss, analytic gradient, and Hessian here."""

    name = "rosenbrock"

    def hvp(
        self, params: FloatArray, vector: FloatArray, context: Any = None
    ) -> FloatArray:
        raise NotImplementedError
