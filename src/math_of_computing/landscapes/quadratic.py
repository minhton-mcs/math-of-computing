"""Quadratic landscape draft, including the P19 stochastic wrapper."""

from typing import Any

from math_of_computing.core import FloatArray
from math_of_computing.landscapes._template import LandscapeTemplate


class QuadraticLandscape(LandscapeTemplate):
    """Implement the deterministic symmetric-positive-definite quadratic here."""

    name = "quadratic"

    def hvp(
        self, params: FloatArray, vector: FloatArray, context: Any = None
    ) -> FloatArray:
        raise NotImplementedError


# Keep the stochastic quadratic as a wrapper around QuadraticLandscape. It is
# supporting P19 infrastructure, not a separately registered sixth landscape.
