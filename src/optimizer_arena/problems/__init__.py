"""Machine-checkable problem adapters and their registry."""

from optimizer_arena.problems.registry import get_problem, iter_problems, register_problem

__all__ = ["get_problem", "iter_problems", "register_problem"]
