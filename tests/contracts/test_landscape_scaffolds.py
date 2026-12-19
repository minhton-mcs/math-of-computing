"""The five required landscape modules keep exact registry names and never register placeholders."""

from optimizer_arena.landscapes import iter_landscapes
from optimizer_arena.landscapes._template import LandscapeTemplate
from optimizer_arena.landscapes.logistic_regression import (
    LogisticRegressionLandscape,
)
from optimizer_arena.landscapes.mlp import MlpLandscape
from optimizer_arena.landscapes.quadratic import QuadraticLandscape
from optimizer_arena.landscapes.reddi_online import ReddiOnlineLandscape
from optimizer_arena.landscapes.rosenbrock import RosenbrockLandscape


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
