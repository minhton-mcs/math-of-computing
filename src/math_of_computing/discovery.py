"""Discover independently owned registration modules by package convention."""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Sequence

DEFAULT_REGISTRATION_PACKAGES = (
    "math_of_computing.optimizers",
    "math_of_computing.landscapes",
    "math_of_computing.problems",
    "math_of_computing.experiments",
)
_INFRASTRUCTURE_MODULES = {"registry", "runner"}


def _is_public_module(module_name: str, package_name: str) -> bool:
    relative_parts = module_name.removeprefix(f"{package_name}.").split(".")
    return all(
        not part.startswith("_") and part not in _INFRASTRUCTURE_MODULES
        for part in relative_parts
    )


def discover(
    packages: Sequence[str] = DEFAULT_REGISTRATION_PACKAGES,
) -> tuple[str, ...]:
    """Import public domain modules below ``packages`` and return their names.

    Private files plus registry and runner infrastructure are skipped. Python's
    import cache makes repeated calls safe: registration runs at most once per
    process.
    """
    module_names: list[str] = []
    for package_name in packages:
        package = importlib.import_module(package_name)
        discovered = sorted(
            module_info.name
            for module_info in pkgutil.walk_packages(
                package.__path__, prefix=f"{package.__name__}."
            )
            if _is_public_module(module_info.name, package.__name__)
        )
        for module_name in discovered:
            importlib.import_module(module_name)
        module_names.extend(discovered)
    return tuple(module_names)
