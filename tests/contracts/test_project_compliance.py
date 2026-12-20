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
def test_every_required_anchor_is_verified() -> None:
    verified = {
        p.metadata.problem_id for p in iter_problems()
        if p.metadata.kind == "anchor" and p.metadata.status == "verified"
    }
    assert ANCHOR_IDS <= verified


@pytest.mark.compliance
def test_every_required_anchor_has_at_least_fifty_regular_instances() -> None:
    covered = {
        p.metadata.problem_id for p in iter_problems()
        if p.metadata.kind == "anchor" and p.metadata.regular_instances >= 50
    }
    assert ANCHOR_IDS <= covered
