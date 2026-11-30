"""Small handwritten-MLP landscape draft."""

from typing import Any

from math_of_computing.core import FloatArray
from math_of_computing.landscapes._template import LandscapeTemplate


class MlpLandscape(LandscapeTemplate):
    """Implement flat packing, forward/backward passes, HVPs, and sharpness."""

    name = "mlp"

    def hvp(
        self, params: FloatArray, vector: FloatArray, context: Any = None
    ) -> FloatArray:
        raise NotImplementedError
