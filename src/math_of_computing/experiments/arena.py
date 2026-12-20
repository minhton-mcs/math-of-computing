"""Run and summarize the Optimizer Arena's fixed benchmark scenarios."""

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
import json
from statistics import median
from time import perf_counter
from typing import Any

import numpy as np

from math_of_computing.environment import OptimizationEnvironment
from math_of_computing.experiments._results import _jsonable
from math_of_computing.experiments.registry import get_experiment
from math_of_computing.landscapes.rosenbrock import RosenbrockLandscape
from math_of_computing.optimizers.registry import get_optimizer

DEFAULT_SEEDS = (0, 1, 2)
SCENARIOS = ("P01", "P02", "P06", "P11", "P17", "P19", "rosenbrock")


@dataclass(frozen=True)
class Measurement:
    optimizer: str
    metrics: dict[str, float | None]
    learning_rate: float | None = None
    outcome: str = "completed"


def _loss_factor(losses: Sequence[float], start: int, *, power: float) -> float | None:
    """Geometric factor of loss**power per update on a zero-minimum objective."""
    if losses[start] == 0:
        return None
    updates = len(losses) - 1 - start
    return (losses[-1] / losses[start]) ** (power / updates)


def _run_rosenbrock(seed: int) -> dict[str, Any]:
    started = perf_counter()
    landscape = RosenbrockLandscape(dim=2)
    steps, learning_rate, noise_std = 200, 0.0005, 0.1
    actions = {
        "gd": {"eta": learning_rate},
        "nesterov": {"eta": learning_rate, "beta": 0.8},
        "sgd": {"learning_rate": learning_rate},
    }

    def sample_noise(rng: np.random.Generator, _step: int) -> np.ndarray:
        return rng.normal(0.0, noise_std, size=landscape.dim)

    metrics = {}
    for method, action in actions.items():
        env = OptimizationEnvironment(get_optimizer(method), landscape, sample_noise)
        initial = env.reset(seed).params
        params = initial
        losses = [landscape.loss(params)]
        for _ in range(steps):
            params = env.step(action).state.params
            losses.append(landscape.loss(params))
        metrics[method] = {
            "initial_params": initial,
            "final_params": params,
            "clean_losses": losses,
            "clean_loss_factor": _loss_factor(losses, 0, power=1.0),
        }

    return {
        "configuration": {
            "dimension": landscape.dim,
            "a": landscape.a,
            "b": landscape.b,
            "init_scale": landscape.init_scale,
            "noise_model": "normal",
            "noise_standard_deviation": noise_std,
            "iterations_per_optimizer": steps,
            "gradient_evaluations_per_optimizer": steps,
            "actions": actions,
        },
        "metrics": metrics,
        "runtime_seconds": perf_counter() - started,
    }


def _measurements(scenario: str, metrics: dict[str, Any]) -> list[Measurement]:
    match scenario:
        case "P01":
            return [Measurement("gd", {
                "contraction_factor": _loss_factor(metrics["losses"], 0, power=0.5),
                "theoretical_factor": metrics["rate_theory"],
            })]
        case "P02":
            measurements = []
            for name, label, theory in (("gd", "gd", "gd_rate"), ("heavy_ball", "heavy-ball", "hb_rate")):
                losses = metrics["losses"][name]
                measurements.append(Measurement(label, {
                    "contraction_factor": _loss_factor(losses, len(losses) - 21, power=0.5),
                    "theoretical_factor": metrics[theory],
                }))
            return measurements
        case "P06":
            return [
                Measurement(method, {"loss_gap_factor": result["loss_gap_factor"]})
                for method, result in metrics.items()
            ]
        case "P11":
            return [
                Measurement(method, {"average_regret": metrics[f"{method}_avg_regret"]})
                for method in metrics["traces"]
            ]
        case "P17":
            measurements = []
            for method, arm in metrics.items():
                if arm["status"] != "completed":
                    measurements.append(Measurement(method, {}, outcome=arm["status"]))
                    continue
                for result in arm["runs"]:
                    measurements.append(Measurement(
                        method, {"tail_median_ratio": result.get("tail_median_ratio")},
                        learning_rate=result["learning_rate"], outcome=result["status"],
                    ))
            return measurements
        case "P19":
            return [Measurement("sgd", {
                metric: metrics[metric]
                for metric in ("rel_error_lyapunov", "rel_error_continuous")
            })]
        case "rosenbrock":
            return [
                Measurement(method, {"clean_loss_factor": result["clean_loss_factor"]})
                for method, result in metrics.items()
            ]
    raise ValueError(f"unknown arena scenario: {scenario}")


def _run_one(scenario: str, seed: int) -> dict[str, Any]:
    started = perf_counter()
    record = {"scenario": scenario, "seed": seed}
    try:
        if scenario == "rosenbrock":
            result = _run_rosenbrock(seed)
        else:
            result = asdict(get_experiment(scenario).run(seed))
        measurements = _measurements(scenario, result["metrics"])
        unavailable = [
            f"{item.optimizer}: {result['metrics'][item.optimizer]['reason']}"
            for item in measurements if item.outcome in {"skipped", "incompatible"}
        ]
        record.update({
            "status": "failed" if unavailable else "completed",
            "result": _jsonable(result),
            "measurements": [_jsonable(asdict(item)) for item in measurements],
        })
        if unavailable:
            record["error"] = "\n".join(unavailable)
        # Check each scenario before it can invalidate the aggregate JSON.
        json.dumps(record, allow_nan=False)
        return record
    except Exception as error:
        return {
            "scenario": scenario,
            "seed": seed,
            "status": "failed",
            "runtime_seconds": perf_counter() - started,
            "error": f"{type(error).__name__}: {error}",
        }


def _summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    groups = defaultdict(list)
    for run in runs:
        for item in run.get("measurements", []):
            key = (run["scenario"], item["optimizer"], item["learning_rate"])
            groups[key].append(item)

    summaries = []
    for (scenario, optimizer, learning_rate), items in groups.items():
        values = defaultdict(list)
        for item in items:
            for name, value in item["metrics"].items():
                if value is not None:
                    values[name].append(value)
        summaries.append({
            "scenario": scenario,
            "optimizer": optimizer,
            "learning_rate": learning_rate,
            "outcomes": dict(Counter(item["outcome"] for item in items)),
            "metrics": {
                name: {"count": len(series), "min": min(series), "median": median(series), "max": max(series)}
                for name, series in values.items()
            },
        })
    completed = sum(run["status"] == "completed" for run in runs)
    return {"completed": completed, "failed": len(runs) - completed, "measurements": summaries}


def run_arena(seeds: Sequence[int]) -> dict[str, Any]:
    started = perf_counter()
    runs = [_run_one(scenario, seed) for seed in seeds for scenario in SCENARIOS]
    return {
        "schema_version": 1,
        "scope": "arena",
        "seeds": list(seeds),
        "runs": runs,
        "summary": _summarize(runs),
        "runtime_seconds": perf_counter() - started,
    }
