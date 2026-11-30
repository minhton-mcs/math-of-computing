"""Runtime registry for implemented landscape adapters."""

from optimizer_arena.core import Landscape

_LANDSCAPES: dict[str, Landscape] = {}


def _discover_modules() -> None:
    from optimizer_arena.discovery import discover

    discover(("optimizer_arena.landscapes",))


def register_landscape(landscape: Landscape) -> None:
    if not isinstance(landscape, Landscape):
        raise TypeError("landscape must satisfy the Landscape interface")
    if landscape.name in _LANDSCAPES:
        raise ValueError(f"landscape already registered: {landscape.name}")
    _LANDSCAPES[landscape.name] = landscape


def get_landscape(name: str) -> Landscape:
    _discover_modules()
    try:
        return _LANDSCAPES[name]
    except KeyError as error:
        raise KeyError(f"unknown landscape: {name}") from error


def iter_landscapes() -> tuple[Landscape, ...]:
    _discover_modules()
    return tuple(_LANDSCAPES[name] for name in sorted(_LANDSCAPES))
