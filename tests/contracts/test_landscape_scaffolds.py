"""The five required landscape modules keep exact registry names and never register placeholders."""

from math_of_computing.landscapes import iter_landscapes
from math_of_computing.landscapes._template import LandscapeTemplate
from math_of_computing.landscapes.logistic_regression import (
    LogisticRegressionLandscape,
)
from math_of_computing.landscapes.mlp import MlpLandscape
from math_of_computing.landscapes.quadratic import QuadraticLandscape
from math_of_computing.landscapes.reddi_online import ReddiOnlineLandscape
from math_of_computing.landscapes.rosenbrock import RosenbrockLandscape


def test_required_landscape_drafts_have_exact_registry_names() -> None:
    drafts = (
        QuadraticLandscape,
        RosenbrockLandscape,
        LogisticRegressionLandscape,
        MlpLandscape,
        ReddiOnlineLandscape,
    )

    assert {draft.name for draft in drafts} == {
        "quadratic",
        "rosenbrock",
        "logistic-regression",
        "mlp",
        "reddi-online",
    }


def test_landscape_drafts_do_not_register_placeholders() -> None:
    assert not any(
        isinstance(landscape, LandscapeTemplate) for landscape in iter_landscapes()
    )
