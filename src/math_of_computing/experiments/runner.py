"""Run all registered experiments or the experiment attached to one problem."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from math_of_computing.experiments.registry import get_experiment, iter_experiments


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("experiment results must not contain non-finite floats")
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--all", action="store_true", help="run every experiment")
    scope.add_argument("--problem", help="run the experiment for one problem ID")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output", type=Path, default=Path("results/experiment_results.json")
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        experiments = iter_experiments() if args.all else (get_experiment(args.problem),)
    except KeyError as error:
        build_parser().error(str(error))
    results = [_jsonable(asdict(experiment.run(args.seed))) for experiment in experiments]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return 0 if results else 1


if __name__ == "__main__":
    raise SystemExit(main())
