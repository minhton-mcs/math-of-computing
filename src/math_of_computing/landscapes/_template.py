"""Non-registered landscape shape; copy it to a named file here."""

from typing import Any, Sequence

from math_of_computing.core import FloatArray, GradientCheckCase


class LandscapeTemplate:
    name = "replace-me"

    def initialize(self, seed: int) -> FloatArray:
        raise NotImplementedError

    def loss(self, params: FloatArray, context: Any = None) -> float:
        raise NotImplementedError

    def grad(self, params: FloatArray, context: Any = None) -> FloatArray:
        raise NotImplementedError

    def gradient_check_cases(self) -> Sequence[GradientCheckCase]:
        raise NotImplementedError
