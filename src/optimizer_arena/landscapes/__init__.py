"""Landscape adapters and their registry."""

from optimizer_arena.landscapes.registry import (
    get_landscape,
    iter_landscapes,
    register_landscape,
)

__all__ = ["get_landscape", "iter_landscapes", "register_landscape"]
