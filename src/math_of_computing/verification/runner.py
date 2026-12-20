"""Check the eight required anchors or one explicitly selected problem."""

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

SCHEMA_VERSION = 1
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


def run(problem_id: str | None = None) -> dict[str, Any]:
    if problem_id is not None:
        problems = (get_problem(problem_id),)
    else:
        problems = tuple(
            p for p in iter_problems()
            if p.metadata.kind == "anchor" and p.metadata.problem_id in REQUIRED_ANCHORS
        )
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
                "status": problem.metadata.status,
                "passed": bool(cases) and all(case["passed"] for case in cases),
                "cases": cases,
            }
        )

    verified = {entry["problem_id"] for entry in entries if entry["status"] == "verified"}
    missing = REQUIRED_ANCHORS - verified if problem_id is None else set()
    complete = not missing
    passed = bool(entries) and complete and all(entry["passed"] for entry in entries)
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "scope": problem_id or "all",
        "summary": {
            "passed": passed,
            "registered_problems": len(entries),
            "verified_problems": len(verified),
            "required_verified_problems": len(REQUIRED_ANCHORS) if problem_id is None else 0,
            "missing_verified_anchors": sorted(missing),
            "total_cases": sum(len(entry["cases"]) for entry in entries),
        },
        "problems": entries,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", help="run one registered problem ID")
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
        results = run(args.problem)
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
