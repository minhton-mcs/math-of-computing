"""Final inventory gates. These tests are intentionally red in the scaffold."""

import pytest

from math_of_computing.landscapes import iter_landscapes
from math_of_computing.optimizers import iter_optimizers
from math_of_computing.problems import iter_problems

EXPECTED_OPTIMIZERS = {
    "gd",
    "heavy-ball",
    "nesterov",
    "adagrad",
    "rmsprop",
    "adam",
    "adamw",
    "amsgrad",
    "sgd",
}
EXPECTED_LANDSCAPES = {
    "quadratic",
    "rosenbrock",
    "logistic-regression",
    "mlp",
    "reddi-online",
}
ANCHOR_IDS = {"P01", "P02", "P03", "P04", "P06", "P11", "P17", "P19"}


@pytest.mark.compliance
def test_all_nine_optimizers_are_registered() -> None:
    assert {optimizer.name for optimizer in iter_optimizers()} == EXPECTED_OPTIMIZERS


@pytest.mark.compliance
def test_all_five_landscapes_are_registered() -> None:
    assert {landscape.name for landscape in iter_landscapes()} == EXPECTED_LANDSCAPES


@pytest.mark.compliance
def test_twenty_verified_problems_include_every_anchor() -> None:
    problems = iter_problems()
    verified = {p.metadata.problem_id for p in problems if p.metadata.status == "verified"}
    anchors = {p.metadata.problem_id for p in problems if p.metadata.kind == "anchor"}
    assert len(verified) >= 20
    assert ANCHOR_IDS <= anchors


@pytest.mark.compliance
def test_regular_instance_total_is_at_least_one_thousand() -> None:
    assert sum(p.metadata.regular_instances for p in iter_problems()) >= 1_000
