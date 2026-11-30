"""Optimizer adapters and their registry."""

from math_of_computing.optimizers.registry import (
    get_optimizer,
    iter_optimizers,
    register_optimizer,
)

__all__ = ["get_optimizer", "iter_optimizers", "register_optimizer"]
