"""Published Reddi online counterexample landscape draft."""

from optimizer_arena.core import FloatArray
from optimizer_arena.landscapes._template import LandscapeTemplate


class ReddiOnlineLandscape(LandscapeTemplate):
    """Implement the published online sequence and interval projection here."""

    name = "reddi-online"

    def project(self, params: FloatArray) -> FloatArray:
        raise NotImplementedError
