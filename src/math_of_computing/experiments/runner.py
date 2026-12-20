"""Run the multi-seed Optimizer Arena or registered problem experiments."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from math_of_computing.experiments._results import _jsonable
from math_of_computing.experiments.arena import DEFAULT_SEEDS, run_arena
from math_of_computing.experiments.registry import get_experiment, iter_experiments


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--all", action="store_true", help="run every experiment")
    scope.add_argument("--problem", help="run the experiment for one problem ID")
    scope.add_argument("--arena", action="store_true", help="run the Optimizer Arena")
    parser.add_argument("--seed", type=int, help="run one seed (arena defaults to 0, 1, 2)")
    parser.add_argument("--output", type=Path, help="override the default JSON output path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.arena:
        if args.seed is not None and args.seed < 0:
            parser.error("--seed must be non-negative in arena mode")
        results = run_arena(DEFAULT_SEEDS if args.seed is None else (args.seed,))
        output = args.output or Path("results/arena.json")
        exit_code = int(results["summary"]["failed"] > 0)
    else:
        try:
            experiments = iter_experiments() if args.all else (get_experiment(args.problem),)
        except KeyError as error:
            parser.error(str(error))
        seed = 0 if args.seed is None else args.seed
        results = [_jsonable(asdict(experiment.run(seed))) for experiment in experiments]
        output = args.output or Path("results/experiment_results.json")
        exit_code = 0 if results else 1
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
