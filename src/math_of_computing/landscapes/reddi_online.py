"""Published Reddi online counterexample landscape draft."""

from math_of_computing.core import FloatArray
from math_of_computing.landscapes._template import LandscapeTemplate


class ReddiOnlineLandscape(LandscapeTemplate):
    """Implement the published online sequence and interval projection here."""

    name = "reddi-online"

    def project(self, params: FloatArray) -> FloatArray:
        raise NotImplementedError
