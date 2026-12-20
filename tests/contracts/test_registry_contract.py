"""Registration accepts only complete adapters at the public seam."""

from dataclasses import replace

import pytest

from math_of_computing.experiments import register_experiment
from math_of_computing.landscapes import register_landscape
from math_of_computing.optimizers import register_optimizer
from math_of_computing.problems import register_problem
from math_of_computing.problems._problem_template import ProblemTemplate


class NamedOnly:
    name = "incomplete-fixture"
    problem_id = "P99"


@pytest.mark.parametrize(
    "register",
    (register_optimizer, register_landscape, register_experiment),
)
def test_registry_rejects_structurally_incomplete_adapter(register) -> None:
    with pytest.raises(TypeError, match="interface"):
        register(NamedOnly())


def test_problem_registry_rejects_draft_problem() -> None:
    draft = ProblemTemplate()
    draft.metadata = replace(draft.metadata, problem_id="P99", status="draft")

    with pytest.raises(ValueError, match="draft"):
        register_problem(draft)
