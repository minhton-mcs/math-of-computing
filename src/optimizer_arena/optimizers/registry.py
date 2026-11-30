"""Runtime registry for implemented optimizer adapters."""

from optimizer_arena.core import Optimizer

_OPTIMIZERS: dict[str, Optimizer] = {}


def _discover_modules() -> None:
    from optimizer_arena.discovery import discover

    discover(("optimizer_arena.optimizers",))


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
