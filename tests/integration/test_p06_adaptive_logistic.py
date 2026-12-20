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

    assert set(run.metrics) == {"adam", "adamw", "adamw_no_decay", "adagrad"}
    assert run.metrics["adam"] == run.metrics["adamw_no_decay"]
    for metrics in run.metrics.values():
        losses = metrics["losses"]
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
