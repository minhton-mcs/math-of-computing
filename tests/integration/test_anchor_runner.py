"""The project check covers exactly the eight assigned anchors."""

from dataclasses import replace

import pytest

from math_of_computing.core import AdversarialCase, CheckResult, InvariantResult, ProblemMetadata
from math_of_computing.verification import runner

ANCHORS = ("P01", "P02", "P03", "P04", "P06", "P11", "P17", "P19")


class FixtureProblem:
    def __init__(self, problem_id, *, fail=False):
        self.metadata = ProblemMetadata(
            problem_id=problem_id, owner="A", kind="anchor", status="verified",
            title="Fixture", dependency="Independent", optimizers=("gd",),
            landscapes=("quadratic",), source="fixture", invariant_names=("exact", "finite"),
        )
        self.fail = fail

    def generate(self, seed):
        return seed

    def adversarial_cases(self):
        return (
            AdversarialCase("zero", "degenerate", 0, "zero"),
            AdversarialCase("negative", "other", -1, "negative"),
        )

    def reference_solution(self, task):
        return task

    def check(self, submission, task):
        passed = submission == task and not self.fail
        return CheckResult(
            passed, float(passed),
            {"exact": InvariantResult(passed), "finite": InvariantResult(True)},
        )


def test_only_the_required_anchors_count_and_run(monkeypatch):
    problems = [FixtureProblem(pid) for pid in ANCHORS]
    extra = FixtureProblem("P99", fail=True)
    extra.metadata = replace(extra.metadata, kind="extension")
    problems.append(extra)
    monkeypatch.setattr(runner, "iter_problems", lambda: problems)
    results = runner.run()
    assert results["summary"]["passed"]
    assert results["summary"]["verified_problems"] == 8
    assert results["summary"]["total_cases"] == 8 * 52
    assert results["summary"]["missing_verified_anchors"] == []
    assert tuple(p["problem_id"] for p in results["problems"]) == ANCHORS

    problems[0].fail = True
    assert not runner.run()["summary"]["passed"]


@pytest.mark.parametrize("change", [
    {"problem_id": "P99"}, {"kind": "extension"}, {"status": "implemented"},
])
def test_eight_entries_cannot_mask_a_missing_verified_anchor(monkeypatch, change):
    problems = [FixtureProblem(pid) for pid in ANCHORS]
    problems[-1].metadata = replace(problems[-1].metadata, **change)
    monkeypatch.setattr(runner, "iter_problems", lambda: problems)
    summary = runner.run()["summary"]
    assert not summary["passed"]
    assert summary["missing_verified_anchors"] == ["P19"]
