"""Global numerical and offline implementation constraints."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from math_of_computing.core import validated_vector
from math_of_computing.landscapes import iter_landscapes
from math_of_computing.verification import check_gradient

ROOT = Path(__file__).resolve().parents[2]
PROHIBITED_IMPORTS = {
    "autograd",
    "jax",
    "requests",
    "tensorflow",
    "torch",
    "urllib",
    "httpx",
}


def test_source_has_no_prohibited_framework_or_network_imports() -> None:
    violations: list[str] = []
    for path in (ROOT / "src").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                top_level = name.split(".", maxsplit=1)[0]
                if top_level in PROHIBITED_IMPORTS:
                    violations.append(f"{path.relative_to(ROOT)} imports {name}")
    assert not violations, "\n".join(violations)


def test_every_landscape_passes_its_gradient_checks() -> None:
    for landscape in iter_landscapes():
        params = validated_vector(landscape.initialize(seed=0))
        repeated = validated_vector(landscape.initialize(seed=0))
        assert np.array_equal(params, repeated), f"{landscape.name} init is not seeded"

        before = params.copy()
        loss = float(landscape.loss(params, None))
        gradient = validated_vector(
            landscape.grad(params, None), name=f"{landscape.name} gradient"
        )
        assert np.isfinite(loss), f"{landscape.name} loss is not finite"
        assert gradient.shape == params.shape
        assert np.array_equal(params, before), f"{landscape.name} mutates params"

        cases = tuple(landscape.gradient_check_cases())
        assert cases, f"{landscape.name} has no gradient-check case"
        for case in cases:
            error = check_gradient(
                landscape.loss,
                landscape.grad,
                case.params,
                case.context,
                case.step_size,
            )
            assert error.passed, f"{landscape.name}/{case.case_id}: {error}"
