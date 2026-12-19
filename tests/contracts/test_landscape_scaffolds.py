"""The five required landscape drafts are named, importable, and unregistered."""

from optimizer_arena.landscapes import iter_landscapes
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
    # Only completed required landscapes may register; drafts and templates never do.
    registered = {landscape.name for landscape in iter_landscapes()}
    assert registered <= {
        "quadratic",
        "rosenbrock",
        "logistic-regression",
        "mlp",
        "reddi-online",
    }
    assert "replace-me" not in registered
