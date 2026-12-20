"""Check arena orchestration with runnable, shortened versions of the longest experiments."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from math_of_computing.experiments import arena, get_experiment, runner
from math_of_computing.experiments.p17_edge_of_stability import P17EdgeOfStabilityExperiment
from math_of_computing.experiments.p19_sgd_covariance import P19Experiment


@pytest.fixture
def short_experiments(monkeypatch):
    experiments = {
        "P17": P17EdgeOfStabilityExperiment(
            gd_learning_rates=(1.0, 3.0), rmsprop_learning_rates=(0.01,),
            steps=600, checkpoint_every=25,
        ),
        "P19": P19Experiment(steps=500),
    }

    def lookup(problem_id):
        if problem_id in experiments:
            return experiments[problem_id]
        return get_experiment(problem_id)

    monkeypatch.setattr(arena, "get_experiment", lookup)
    return experiments


def test_arena_default_run_summarizes_all_seeds(short_experiments, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert runner.main(["--arena"]) == 0
    report = json.loads(Path("results/arena.json").read_text())
    assert report["scope"] == "arena"
    assert report["seeds"] == [0, 1, 2]
    assert report["summary"]["completed"] == 21
    assert report["summary"]["failed"] == 0

    runs = {(item["scenario"], item["seed"]): item for item in report["runs"]}
    assert set(runs) == {
        (scenario, seed)
        for scenario in ("P01", "P02", "P06", "P11", "P17", "P19", "rosenbrock")
        for seed in (0, 1, 2)
    }
    for seed in report["seeds"]:
        gd = runs["P01", seed]["measurements"][0]["metrics"]
        assert gd["contraction_factor"] == pytest.approx(19 / 21, rel=0.01)
        rosenbrock = runs["rosenbrock", seed]["result"]
        assert rosenbrock["configuration"]["gradient_evaluations_per_optimizer"] == 200
        assert rosenbrock["metrics"]["gd"] == rosenbrock["metrics"]["sgd"]
        assert len(rosenbrock["metrics"]["nesterov"]["clean_losses"]) == 201

    summaries = {
        (item["scenario"], item["optimizer"], item["learning_rate"]): item
        for item in report["summary"]["measurements"]
    }
    gd_edge = summaries["P17", "gd", 3.0]
    assert gd_edge["outcomes"]["diverged"] >= 1
    assert summaries["P06", "adamw_no_decay", None]["metrics"]["loss_gap_factor"]["count"] == 3
    assert summaries["P19", "sgd", None]["metrics"]["rel_error_lyapunov"]["count"] == 3


def test_rosenbrock_repeats_seeded_measurements():
    first = arena._run_one("rosenbrock", 0)
    second = arena._run_one("rosenbrock", 0)
    other_seed = arena._run_one("rosenbrock", 1)
    assert first["status"] == second["status"] == other_seed["status"] == "completed"
    assert first["result"]["metrics"] == second["result"]["metrics"]
    assert first["measurements"] == second["measurements"]
    assert (
        first["result"]["metrics"]["gd"]["initial_params"]
        != other_seed["result"]["metrics"]["gd"]["initial_params"]
    )


def test_arena_keeps_other_runs_after_execution_and_serialization_errors(short_experiments, tmp_path):
    class RaisingExperiment:
        def run(self, seed):
            raise RuntimeError(f"experiment failed for seed {seed}")

    class NonfiniteExperiment:
        def run(self, seed):
            result = get_experiment("P02").run(seed)
            return replace(result, metrics={**result.metrics, "invalid": np.array([np.nan])})

    short_experiments.update(P01=RaisingExperiment(), P02=NonfiniteExperiment())
    output = tmp_path / "custom" / "arena.json"
    assert runner.main(["--arena", "--seed", "7", "--output", str(output)]) == 1
    report = json.loads(output.read_text())
    assert report["seeds"] == [7]
    assert report["summary"]["failed"] == 2
    assert report["summary"]["completed"] == 5
    runs = {item["scenario"]: item for item in report["runs"]}
    assert runs["P01"]["error"] == "RuntimeError: experiment failed for seed 7"
    assert runs["P02"]["status"] == "failed"
    assert runs["P02"]["error"].startswith("ValueError:")
    assert runs["rosenbrock"]["status"] == "completed"


def test_legacy_experiment_modes_keep_single_seed_json_lists(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "iter_experiments", lambda: (get_experiment("P01"),))
    assert runner.main(["--all"]) == 0
    default_results = json.loads(Path("results/experiment_results.json").read_text())
    assert [(item["problem_id"], item["seed"]) for item in default_results] == [("P01", 0)]
    assert runner.main(["--problem", "P02", "--seed", "7"]) == 0
    selected_results = json.loads(Path("results/experiment_results.json").read_text())
    assert [(item["problem_id"], item["seed"]) for item in selected_results] == [("P02", 7)]
