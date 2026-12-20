"""The scaffold runner must write evidence even while compliance is incomplete."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from math_of_computing.verification import runner


def test_empty_all_runner_writes_failing_results(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(runner, "iter_problems", lambda: ())
    output = tmp_path / "checker-results.json"
    exit_code = runner.main(["--output", str(output)])
    results = json.loads(output.read_text(encoding="utf-8"))
    assert exit_code == 1
    assert results["summary"]["passed"] is False
    assert results["summary"]["registered_problems"] == 0
    assert results["summary"]["required_verified_problems"] == 8
    assert results["summary"]["missing_verified_anchors"] == [
        "P01", "P02", "P03", "P04", "P06", "P11", "P17", "P19"
    ]


def test_checker_cli_discovers_a_problem_file_in_a_fresh_process(tmp_path) -> None:
    source_root = Path(__file__).parents[2] / "src"
    copied_source = tmp_path / "src"
    shutil.copytree(source_root, copied_source)
    module = (
        copied_source
        / "math_of_computing"
        / "problems"
        / "p99_fixture.py"
    )
    module.write_text(
        '''from math_of_computing.core import (
    AdversarialCase, CheckResult, InvariantResult, ProblemMetadata,
)
from math_of_computing.problems import register_problem

class FixtureProblem:
    metadata = ProblemMetadata(
        problem_id="P99", owner="A", kind="extension", status="verified",
        title="Discovery fixture", dependency="Independent",
        optimizers=("gd",), landscapes=("quadratic",), source="fixture",
        invariant_names=("exact", "finite"), regular_instances=50,
    )
    def generate(self, seed): return {"answer": seed}
    def reference_solution(self, task): return task["answer"]
    def adversarial_cases(self):
        return (
            AdversarialCase("zero", "degenerate", {"answer": 0}, "zero"),
            AdversarialCase("negative", "other", {"answer": -1}, "negative"),
        )
    def incorrect_submissions(self, task): return (task["answer"] + 1,)
    def check(self, submission, task):
        passed = submission == task["answer"]
        invariant = InvariantResult(passed=passed)
        return CheckResult(
            passed, float(passed), {"exact": invariant, "finite": invariant}
        )

register_problem(FixtureProblem())
''',
        encoding="utf-8",
    )
    output = tmp_path / "P99.json"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(copied_source)

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "math_of_computing.verification.runner",
            "--problem",
            "P99",
            "--output",
            str(output),
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    results = json.loads(output.read_text(encoding="utf-8"))
    assert results["scope"] == "P99"
    assert results["summary"]["registered_problems"] == 1


def test_experiment_cli_discovers_an_experiment_file_in_a_fresh_process(
    tmp_path,
) -> None:
    source_root = Path(__file__).parents[2] / "src"
    copied_source = tmp_path / "src"
    shutil.copytree(source_root, copied_source)
    module = (
        copied_source
        / "math_of_computing"
        / "experiments"
        / "p99_fixture.py"
    )
    module.write_text(
        '''from math_of_computing.experiments import register_experiment
from math_of_computing.core import ExperimentResult

class FixtureExperiment:
    problem_id = "P99"
    def run(self, seed):
        return ExperimentResult(
            problem_id=self.problem_id,
            seed=seed,
            configuration={"fixture": True},
            metrics={"loss": 0.0},
            runtime_seconds=0.0,
        )

register_experiment(FixtureExperiment())
''',
        encoding="utf-8",
    )
    output = tmp_path / "experiment-P99.json"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(copied_source)

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "math_of_computing.experiments.runner",
            "--problem",
            "P99",
            "--seed",
            "7",
            "--output",
            str(output),
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    results = json.loads(output.read_text(encoding="utf-8"))
    assert results == [
        {
            "configuration": {"fixture": True},
            "metrics": {"loss": 0.0},
            "problem_id": "P99",
            "runtime_seconds": 0.0,
            "seed": 7,
        }
    ]
