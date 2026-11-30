"""Optimizer adapters and their registry."""

from optimizer_arena.optimizers.registry import (
    get_optimizer,
    iter_optimizers,
    register_optimizer,
)

__all__ = ["get_optimizer", "iter_optimizers", "register_optimizer"]
