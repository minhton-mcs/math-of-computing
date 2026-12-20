"""Behavioral contract applied to every registered problem adapter."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, is_dataclass
from typing import Any

import numpy as np

from math_of_computing.core import CheckResult
from math_of_computing.problems import iter_problems


def _canonical(value: Any) -> Any:
    if is_dataclass(value):
        return _canonical(asdict(value))
    if isinstance(value, np.ndarray):
        assert np.all(np.isfinite(value))
        return ("array", str(value.dtype), value.shape, value.tobytes().hex())
    if isinstance(value, np.generic):
        return _canonical(value.item())
    if isinstance(value, dict):
        return tuple(sorted((str(key), _canonical(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_canonical(item) for item in value)
    if isinstance(value, float):
        assert math.isfinite(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise AssertionError(f"task values must be deterministic data, got {type(value)!r}")


def _schema(value: Any) -> Any:
    if is_dataclass(value):
        return (type(value).__qualname__, _schema(asdict(value)))
    if isinstance(value, np.ndarray):
        return ("array", str(value.dtype), value.ndim)
    if isinstance(value, dict):
        return ("mapping", tuple(sorted((str(key), _schema(item)) for key, item in value.items())))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_schema(item) for item in value))
    return type(value).__qualname__


def _assert_valid_result(problem, result: CheckResult, elapsed: float) -> None:
    assert isinstance(result, CheckResult)
    assert elapsed < 10.0
    assert 0.0 <= result.score <= 1.0
    assert set(problem.metadata.invariant_names) <= set(result.invariants)


def test_every_registered_problem_satisfies_the_full_contract() -> None:
    for problem in iter_problems():
        metadata = problem.metadata
        assert metadata.regular_instances >= 50
        assert len(metadata.invariant_names) >= 2
        assert metadata.source.strip()
        assert metadata.optimizers
        assert metadata.landscapes

        tasks = [problem.generate(seed) for seed in range(metadata.regular_instances)]
        assert len({_canonical(task) for task in tasks}) == metadata.regular_instances
        assert all(
            _canonical(task) == _canonical(problem.generate(seed))
            for seed, task in enumerate(tasks)
        )
        regular_schema = _schema(tasks[0])
        assert all(_schema(task) == regular_schema for task in tasks)

        for task in tasks:
            reference = problem.reference_solution(task)
            _canonical(reference)
            started = time.perf_counter()
            result = problem.check(reference, task)
            elapsed = time.perf_counter() - started
            _canonical(result)
            _assert_valid_result(problem, result, elapsed)
            assert result.passed

        adversarial = tuple(problem.adversarial_cases())
        assert len(adversarial) >= 2
        assert any(
            case.category in {"degenerate", "ill-conditioned", "reasoning-breaking"}
            for case in adversarial
        )
        assert len({case.case_id for case in adversarial}) == len(adversarial)
        for case in adversarial:
            started = time.perf_counter()
            result = problem.check(problem.reference_solution(case.task), case.task)
            elapsed = time.perf_counter() - started
            _canonical(result)
            _assert_valid_result(problem, result, elapsed)
            assert result.passed

        incorrect = tuple(problem.incorrect_submissions(tasks[0]))
        assert incorrect
        for submission in incorrect:
            started = time.perf_counter()
            result = problem.check(submission, tasks[0])
            elapsed = time.perf_counter() - started
            _canonical(result)
            _assert_valid_result(problem, result, elapsed)
            assert not result.passed
