"""Landscape adapters and their registry."""

from math_of_computing.landscapes.registry import (
    get_landscape,
    iter_landscapes,
    register_landscape,
)

__all__ = ["get_landscape", "iter_landscapes", "register_landscape"]
