"""Check the eight required anchors, every registered problem, or one selected problem."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from math_of_computing.core import CheckResult
from math_of_computing.problems.registry import get_problem, iter_problems

SCHEMA_VERSION = 2
CHECKER_LIMIT_SECONDS = 10.0
REQUIRED_ANCHORS = frozenset({"P01", "P02", "P03", "P04", "P06", "P11", "P17", "P19"})


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("results must not contain non-finite floats")
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def _run_case(problem, task: Any, case_id: str, seed: int | None) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        submission = problem.reference_solution(task)
        result = problem.check(submission, task)
        if not isinstance(result, CheckResult):
            raise TypeError("checker must return CheckResult")
        elapsed = time.perf_counter() - started
        passed = result.passed and elapsed <= CHECKER_LIMIT_SECONDS
        return {
            "case_id": case_id,
            "seed": seed,
            "passed": passed,
            "score": result.score,
            "invariants": _jsonable(result.invariants),
            "runtime_seconds": elapsed,
            "diagnostics": _jsonable(result.diagnostics),
        }
    except Exception as error:  # keep one bad checker from aborting R8
        elapsed = time.perf_counter() - started
        return {
            "case_id": case_id,
            "seed": seed,
            "passed": False,
            "score": 0.0,
            "invariants": {},
            "runtime_seconds": elapsed,
            "diagnostics": {"error": f"{type(error).__name__}: {error}"},
        }


def run(problem_id: str | None = None, *, include_extensions: bool = False) -> dict[str, Any]:
    """Run every instance of the selected problems.

    The default scope is the eight required anchors. ``include_extensions`` adds
    every other registered problem. A project run passes when every required
    anchor is registered and every case passes; review status is reported
    separately and does not affect the outcome.
    """
    if problem_id is not None:
        problems = (get_problem(problem_id),)
        scope = problem_id
    else:
        problems = tuple(
            p for p in iter_problems()
            if include_extensions or (
                p.metadata.kind == "anchor" and p.metadata.problem_id in REQUIRED_ANCHORS
            )
        )
        scope = "all-registered" if include_extensions else "all"
    entries: list[dict[str, Any]] = []
    for problem in problems:
        cases = [
            _run_case(problem, problem.generate(seed), f"seed-{seed}", seed)
            for seed in range(problem.metadata.regular_instances)
        ]
        cases.extend(
            _run_case(problem, edge.task, edge.case_id, None)
            for edge in problem.adversarial_cases()
        )
        entries.append(
            {
                "problem_id": problem.metadata.problem_id,
                "kind": problem.metadata.kind,
                "status": problem.metadata.status,
                "passed": bool(cases) and all(case["passed"] for case in cases),
                "cases": cases,
            }
        )

    verified = {entry["problem_id"] for entry in entries if entry["status"] == "verified"}
    if problem_id is None:
        anchors = {
            entry["problem_id"] for entry in entries
            if entry["kind"] == "anchor" and entry["problem_id"] in REQUIRED_ANCHORS
        }
        missing = REQUIRED_ANCHORS - anchors
        unverified = anchors - verified
    else:
        missing = unverified = set()
    passed = bool(entries) and not missing and all(entry["passed"] for entry in entries)
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "scope": scope,
        "summary": {
            "passed": passed,
            "registered_problems": len(entries),
            "required_anchors": len(REQUIRED_ANCHORS) if problem_id is None else 0,
            "missing_anchors": sorted(missing),
            "verified_problems": len(verified),
            "unverified_anchors": sorted(unverified),
            "total_cases": sum(len(entry["cases"]) for entry in entries),
            "failed_cases": sum(
                not case["passed"] for entry in entries for case in entry["cases"]
            ),
        },
        "problems": entries,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--problem", help="run one registered problem ID")
    scope.add_argument(
        "--all",
        action="store_true",
        help="also run the registered extensions, not only the eight required anchors",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/checker_results.json"),
        help="JSON results path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        results = run(args.problem, include_extensions=args.all)
    except KeyError as error:
        build_parser().error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return 0 if results["summary"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
