"""Work package D: P17 sharpness-trajectory experiment."""

from dataclasses import asdict
import json

import numpy as np
import pytest

from math_of_computing.core import StepResult
from math_of_computing.experiments import get_experiment
from math_of_computing.experiments import p17_edge_of_stability as experiment_module
from math_of_computing.experiments.runner import _jsonable
from math_of_computing.optimizers.registry import get_optimizer
from math_of_computing.problems import get_problem
from math_of_computing.problems import p17_edge_of_stability as p17

Experiment = experiment_module.P17EdgeOfStabilityExperiment


class StandInGD:
    """``theta - eta * grad`` following the shared optimizer contract.

    Isolates the experiment from WP A's adapter, which (as of the merge of
    2026-12-20) passes the whole ``StepContext`` to ``gradient_fn`` instead of
    ``context.data`` and is therefore rejected by the MLP landscape.
    """

    name = "gd"

    def initialize(self, params):
        return {}

    def step(self, params, state, gradient_fn, context, action=None):
        eta = (action or {})[experiment_module.STEP_SIZE_ACTION["gd"]]
        return StepResult(params=params - eta * gradient_fn(params.copy(), context.data), state={})


class RejectingGD(StandInGD):
    def step(self, params, state, gradient_fn, context, action=None):
        raise ValueError("unsupported GD action")


def lookup_with_stand_in(name):
    return StandInGD() if name == "gd" else get_optimizer(name)


def lookup_without_gd(name):
    if name == "gd":
        raise KeyError("unknown optimizer: gd")
    return get_optimizer(name)


@pytest.fixture(scope="module")
def p17_matched():
    """The experiment on exactly the P17 regular configuration for seed 0."""
    run = Experiment(
        gd_learning_rates=(1.0,), rmsprop_learning_rates=(0.01,), steps=1000,
        checkpoint_every=50, optimizer_lookup=lookup_with_stand_in,
    ).run(0)
    reference = get_problem("P17").reference_solution(get_problem("P17").generate(0))
    return run, reference


def test_registered_with_the_documented_sweep() -> None:
    registered = get_experiment("P17")
    assert isinstance(registered, Experiment)
    assert registered.gd_learning_rates == (0.25, 0.5, 1.0, 2.0)
    assert registered.rmsprop_learning_rates == (0.0025, 0.005, 0.01, 0.02, 0.04)
    assert (registered.steps, registered.checkpoint_every) == (3000, 25)


def test_gd_arm_is_skipped_not_substituted_when_gd_is_unregistered() -> None:
    result = Experiment(
        gd_learning_rates=(1.0,), rmsprop_learning_rates=(0.01,), steps=200,
        checkpoint_every=25, optimizer_lookup=lookup_without_gd,
    ).run(0)
    assert result.metrics["gd"]["status"] == "skipped"
    assert "gd" in result.metrics["gd"]["reason"]
    assert result.metrics["rmsprop"]["status"] == "completed"
    json.dumps(_jsonable(asdict(result)), allow_nan=False)


def test_matches_the_p17_reference_on_its_configuration(p17_matched) -> None:
    run, reference = p17_matched
    gd = run.metrics["gd"]["runs"][0]
    rms = run.metrics["rmsprop"]["runs"][0]
    np.testing.assert_array_equal(gd["checkpoints"], np.arange(0, 1001, 50))
    np.testing.assert_allclose(gd["losses"], reference["losses"], rtol=1e-12)
    np.testing.assert_allclose(gd["ratios"], reference["ratios"], rtol=1e-9)
    assert gd["p17_classification"] == reference["classification"]
    # RMSProp runs through the registered optimizer and environment.
    np.testing.assert_array_equal(rms["losses"], reference["rmsprop"]["losses"])
    np.testing.assert_allclose(rms["ratios"], reference["rmsprop"]["ratios"], rtol=1e-9)
    assert rms["p17_classification"] == reference["rmsprop"]["classification"]
    assert rms["rise_checkpoint_step"] == 50


def test_records_budget_estimator_agreement_and_summary(p17_matched) -> None:
    run, _ = p17_matched
    for arm in ("gd", "rmsprop"):
        record = run.metrics[arm]["runs"][0]
        assert record["status"] == "completed"
        assert record["gradient_evaluations"] == 1001  # 1,000 steps plus one for v_1001
        assert record["hessian_vector_products"] > 0
        assert record["unresolved_estimates"] == 0
        assert record["estimator_max_relative_error"] < 1e-8
        assert 0.9 <= record["tail_median_ratio"] <= 1.1
        assert record["first_edge_step"] is not None
    rms = run.metrics["rmsprop"]["runs"][0]
    # GD's measure misses RMSProp's edge: the raw Hessian ratio stays far below 1.
    assert rms["raw_tail_median_ratio"] < 0.1
    assert rms["governing_sharpness"] == "preconditioned_sharpness"


def test_divergence_is_reported_with_a_json_safe_partial_record() -> None:
    result = Experiment(
        gd_learning_rates=(3.0,), rmsprop_learning_rates=(), steps=600,
        checkpoint_every=25, optimizer_lookup=lookup_with_stand_in,
    ).run(0)
    record = result.metrics["gd"]["runs"][0]
    assert record["status"] == "diverged" and record["diverged_at_step"] > 1
    assert "tail_median_ratio" not in record
    json.dumps(_jsonable(asdict(result)), allow_nan=False)


def test_a_rejected_first_step_is_incompatible_not_divergence() -> None:
    # Regression: an interface mismatch once made every GD run look "diverged at step 1".
    result = Experiment(
        gd_learning_rates=(1.0,), rmsprop_learning_rates=(0.01,), steps=100, checkpoint_every=25,
        optimizer_lookup=lambda name: RejectingGD() if name == "gd" else get_optimizer(name),
    ).run(0)
    assert result.metrics["gd"] == {
        "status": "incompatible",
        "reason": "gd rejected the first step: ValueError: unsupported GD action",
    }
    assert result.metrics["rmsprop"]["status"] == "completed"
    json.dumps(_jsonable(asdict(result)), allow_nan=False)



def test_runs_are_deterministic() -> None:
    def small():
        result = Experiment(
            gd_learning_rates=(), rmsprop_learning_rates=(0.02,), steps=100,
            checkpoint_every=25, optimizer_lookup=lookup_without_gd,
        ).run(3)
        return json.dumps(_jsonable(asdict(result)["metrics"]), sort_keys=True)

    assert small() == small()


@pytest.mark.parametrize(
    "kwargs",
    [dict(steps=0), dict(steps=100, checkpoint_every=30), dict(steps=50, checkpoint_every=25)],
)
def test_invalid_configuration_is_rejected(kwargs) -> None:
    with pytest.raises(ValueError):
        Experiment(**kwargs)


def test_shares_the_problem_decision_rule() -> None:
    assert experiment_module.classify is p17.classify
