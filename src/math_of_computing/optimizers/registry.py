"""Runtime registry for implemented optimizer adapters."""

from math_of_computing.core import Optimizer

_OPTIMIZERS: dict[str, Optimizer] = {}


def _discover_modules() -> None:
    from math_of_computing.discovery import discover

    discover(("math_of_computing.optimizers",))


def register_optimizer(optimizer: Optimizer) -> None:
    if not isinstance(optimizer, Optimizer):
        raise TypeError("optimizer must satisfy the Optimizer interface")
    if optimizer.name in _OPTIMIZERS:
        raise ValueError(f"optimizer already registered: {optimizer.name}")
    _OPTIMIZERS[optimizer.name] = optimizer


def get_optimizer(name: str) -> Optimizer:
    _discover_modules()
    try:
        return _OPTIMIZERS[name]
    except KeyError as error:
        raise KeyError(f"unknown optimizer: {name}") from error


def iter_optimizers() -> tuple[Optimizer, ...]:
    _discover_modules()
    return tuple(_OPTIMIZERS[name] for name in sorted(_OPTIMIZERS))
