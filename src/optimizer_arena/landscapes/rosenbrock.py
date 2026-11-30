"""Rosenbrock landscape draft."""

from typing import Any

from optimizer_arena.core import FloatArray
from optimizer_arena.landscapes._template import LandscapeTemplate


class RosenbrockLandscape(LandscapeTemplate):
    """Implement the loss, analytic gradient, and Hessian here."""

    name = "rosenbrock"

    def hvp(
        self, params: FloatArray, vector: FloatArray, context: Any = None
    ) -> FloatArray:
        raise NotImplementedError
