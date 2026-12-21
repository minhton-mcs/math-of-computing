"""End-to-end WP B benchmark checks against known group log odds."""

import numpy as np
import pytest

from math_of_computing.experiments import get_experiment
from math_of_computing.landscapes.logistic_regression import LogisticRegressionLandscape


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_p06_benchmark_matches_known_optimum_and_zero_decay_control(seed):
    experiment = get_experiment("P06")
    run = experiment.run(seed)
    config = run.configuration
    assert run.metrics == experiment.run(seed).metrics
    assert config["gradient_evaluations_per_optimizer"] == 152
    rows = np.array(config["feature_rows"])
    n = config["samples_per_row"]
    k = np.array(config["positives_per_row"])
    labels = np.concatenate([np.r_[np.ones(i), np.zeros(n - i)] for i in k])
    model = LogisticRegressionLandscape(np.repeat(rows, n, axis=0), labels)
    optimum = np.linalg.solve(np.column_stack([rows, np.ones(3)]), np.log(k / (n - k)))
    np.testing.assert_allclose(model.grad(optimum), 0.0, atol=1e-14)
    assert model.loss(optimum) == pytest.approx(config["minimum_loss"], abs=1e-14)

    assert set(run.metrics) == {"adam", "adam_uncorrected", "adamw", "adamw_no_decay", "adagrad"}
    assert run.metrics["adam"] == run.metrics["adamw_no_decay"]
    for metrics in run.metrics.values():
        losses = metrics["losses"]
        early_losses = metrics["early_losses"]
        assert len(early_losses) == config["early_loss_steps"] + 1
        assert early_losses[::config["loss_interval"]] == losses[
            :1 + config["early_loss_steps"] // config["loss_interval"]
        ]
        first_early_increase = next(
            (step for step, change in enumerate(np.diff(early_losses), start=1) if change > 0),
            None,
        )
        first_increase = metrics["first_loss_increase"]
        if first_increase is None or first_increase <= config["early_loss_steps"]:
            assert first_early_increase == first_increase
        else:
            assert first_early_increase is None
        assert len(losses) == 1 + config["iterations_per_optimizer"] // config["loss_interval"]
        assert losses[0] == pytest.approx(np.log(2))
        assert min(losses) >= config["minimum_loss"] - 1e-14
        assert metrics["final_loss_gap"] == pytest.approx(losses[-1] - model.loss(optimum))
        assert 0 < metrics["loss_gap_factor"] < 1

    # For t=2 the discrepancy from g2 is beta1/(1+beta1) times (g1-g2).
    g1 = model.grad(np.zeros(3))
    x1 = -config["learning_rate"] * g1 / (np.abs(g1) + config["eps"])
    beta = config["beta1"]
    error = beta / (1 + beta) * np.linalg.norm(g1 - model.grad(x1))
    assert error > 0
    assert run.metrics["adam"]["step_2_tracking_error"] == pytest.approx(error)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_p06_uncorrected_adam_first_step_is_inflated_by_the_zero_start(seed):
    run = get_experiment("P06").run(seed)
    config = run.configuration
    rate, beta1, beta2 = config["learning_rate"], config["beta1"], config["beta2"]
    eps = config["eps"]
    assert "step_2_tracking_error" not in run.metrics["adam_uncorrected"]
    n, k = config["samples_per_row"], np.array(config["positives_per_row"])
    labels = np.concatenate([np.r_[np.ones(i), np.zeros(n - i)] for i in k])
    model = LogisticRegressionLandscape(np.repeat(config["feature_rows"], n, axis=0), labels)
    g = np.abs(model.grad(np.zeros(3)))

    # With m_0 = v_0 = 0 the corrected first step is rate * g / (|g| + eps) per coordinate.
    assert run.metrics["adam"]["first_step_size"] == pytest.approx(
        np.max(rate * g / (g + eps)), rel=1e-12
    )
    # Without correction m_1 = (1 - beta1) g and sqrt(v_1) = sqrt(1 - beta2) |g|.
    uncorrected = rate * (1 - beta1) * g / (np.sqrt(1 - beta2) * g + eps)
    assert run.metrics["adam_uncorrected"]["first_step_size"] == pytest.approx(
        np.max(uncorrected), rel=1e-12
    )
    inflation = (1 - beta1) / np.sqrt(1 - beta2)
    assert np.max(uncorrected) == pytest.approx(rate * inflation, rel=1e-4)
    assert run.metrics["adam_uncorrected"]["max_step_size"] > rate * inflation
    for metrics in run.metrics.values():
        increase = metrics["first_loss_increase"]
        assert increase is None or 1 <= increase <= config["iterations_per_optimizer"]
        assert 0 <= metrics["loss_increases_first_30"] <= metrics["loss_increases"]
