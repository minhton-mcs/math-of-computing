"""Runtime registry for implemented or verified problem adapters."""

import re

from optimizer_arena.core import Problem

_ID_PATTERN = re.compile(r"P\d{2}$")
_PROBLEMS: dict[str, Problem] = {}


def _discover_modules() -> None:
    from optimizer_arena.discovery import discover

    discover(("optimizer_arena.problems",))


def register_problem(problem: Problem) -> None:
    if not isinstance(problem, Problem):
        raise TypeError("problem must satisfy the Problem interface")
    problem_id = problem.metadata.problem_id
    if not _ID_PATTERN.fullmatch(problem_id):
        raise ValueError(f"invalid problem ID: {problem_id}")
    if problem_id in _PROBLEMS:
        raise ValueError(f"problem already registered: {problem_id}")
    if problem.metadata.status == "draft":
        raise ValueError(f"draft problem cannot be registered: {problem_id}")
    _PROBLEMS[problem_id] = problem


def get_problem(problem_id: str) -> Problem:
    _discover_modules()
    try:
        return _PROBLEMS[problem_id]
    except KeyError as error:
        raise KeyError(f"unknown problem: {problem_id}") from error


def iter_problems() -> tuple[Problem, ...]:
    _discover_modules()
    return tuple(_PROBLEMS[problem_id] for problem_id in sorted(_PROBLEMS))
