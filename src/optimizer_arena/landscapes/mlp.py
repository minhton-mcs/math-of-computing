"""Small handwritten-MLP landscape draft."""

from typing import Any

from optimizer_arena.core import FloatArray
from optimizer_arena.landscapes._template import LandscapeTemplate


class MlpLandscape(LandscapeTemplate):
    """Implement flat packing, forward/backward passes, HVPs, and sharpness."""

    name = "mlp"

    def hvp(
        self, params: FloatArray, vector: FloatArray, context: Any = None
    ) -> FloatArray:
        raise NotImplementedError
