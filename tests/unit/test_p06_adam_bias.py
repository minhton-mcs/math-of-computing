"""P06 expectation checks against explicit weights and hand-calculated edge cases."""

import math

import numpy as np
import pytest

from math_of_computing.core import StepContext
from math_of_computing.optimizers import get_optimizer
from math_of_computing.optimizers.adam import Adam
from math_of_computing.problems import get_problem
from math_of_computing.problems.p06_adam_bias import P06AdamBias, StationaryGradientTask


def test_p06_registered_tasks_match_explicit_geometric_weights():
    problem = get_problem("P06")
    assert isinstance(problem, P06AdamBias)
    tasks = [problem.generate(seed) for seed in range(50)]
    assert len(set(tasks)) == 50
    for seed, task in enumerate(tasks):
        assert task == problem.generate(np.int64(seed))
        assert task.t == seed + 1
        beta = task.beta1
        assert 0.1 <= beta < 0.95
        assert -2 <= task.gradient_mean < 2
        assert abs(beta**task.t * task.gradient_mean) >= 1e-6
        shortcut = {"expected_m": task.gradient_mean, "expected_m_corrected": task.gradient_mean}
        assert not problem.check(shortcut, task).passed
        weights = [(1 - beta) * beta**j for j in range(task.t)]
        raw = math.fsum(w * task.gradient_mean for w in weights)
        answer = {"expected_m": raw, "expected_m_corrected": raw / math.fsum(weights)}
        result = problem.check(answer, task)
        assert result.passed and result.score == 1.0
        assert result.runtime_seconds < 10.0
        assert set(result.invariants) == {"uncorrected-expectation", "bias-corrected-mean"}
        for wrong in problem.incorrect_submissions(task):
            rejected = problem.check(wrong, task)
            assert not rejected.passed and rejected.score == 0.5


def test_t_counts_adam_updates_from_zero():
    assert isinstance(get_optimizer("adam"), Adam)
    problem = P06AdamBias()
    optimizer = Adam(beta1=0.9)
    params = np.zeros(1)
    state = optimizer.initialize(params)
    for t in range(1, 3):
        step = optimizer.step(params, state, lambda x, data: np.array([2.0]), StepContext(t))
        params, state = step.params, step.state
        task = StationaryGradientTask(beta1=0.9, t=t, gradient_mean=2.0)
        raw = state["m"][0]
        assert state["step"] == task.t
        assert problem.check({"expected_m": raw, "expected_m_corrected": 2.0}, task).passed
    assert raw == pytest.approx(0.38)


@pytest.mark.parametrize(("case_id", "t", "raw", "corrected"), [
    ("vanishing-bias", 50, 1.0, 1.0),
    ("zero-momentum", 3, -2.0, -2.0),
    ("near-one-first-step", 1, 3e-6, 3.0),
    ("two-step-changing-mean", 2, 1.0, 4 / 3),
])
def test_p06_adversarial_answers_and_independent_scoring(case_id, t, raw, corrected):
    problem = P06AdamBias()
    case = next(c for c in problem.adversarial_cases() if c.case_id == case_id)
    assert case.task.t == t
    answer = {"expected_m": raw, "expected_m_corrected": corrected}
    assert problem.check(answer, case.task).passed
    for key, invariant in (
        ("expected_m", "uncorrected-expectation"),
        ("expected_m_corrected", "bias-corrected-mean"),
    ):
        result = problem.check({**answer, key: answer[key] + 0.1}, case.task)
        assert not result.passed and result.score == 0.5
        assert not result.invariants[invariant].passed
        assert result.invariants[invariant].tolerance == 1e-12


def test_p06_rejects_missing_correction_and_wrong_step_exponent():
    problem = P06AdamBias()
    task = StationaryGradientTask(beta1=0.9, t=2, gradient_mean=2.0)
    correct = {"expected_m": 0.38, "expected_m_corrected": 2.0}
    assert problem.check(correct, task).passed
    assert not problem.check({**correct, "expected_m_corrected": 0.38}, task).passed
    assert not problem.check({**correct, "expected_m": 0.2}, task).passed
    assert problem.check({**correct, "expected_m": 0.38 + 5e-13}, task).passed
    assert not problem.check({**correct, "expected_m": 0.38 + 2e-12}, task).passed


def test_p06_rejects_wrong_answers_when_large_moments_coincide():
    problem = P06AdamBias()
    task = StationaryGradientTask(beta1=0.9, t=10**400, gradient_mean=1e30)
    answer = {"expected_m": task.gradient_mean, "expected_m_corrected": task.gradient_mean}
    assert problem.check(answer, task).passed
    assert all(
        not problem.check(wrong, task).passed for wrong in problem.incorrect_submissions(task)
    )


@pytest.mark.parametrize("seed", [True, -1, 0.5])
def test_p06_invalid_seed(seed):
    with pytest.raises(ValueError, match="seed"):
        P06AdamBias().generate(seed)


@pytest.mark.parametrize(("beta1", "t", "mean"), [
    (1, 2, 1.0), (-0.1, 2, 1.0), (0.5, 0, 1.0), (0.5, True, 1.0),
    (0.5, 2.5, 1.0), (0.5, 1, np.inf),
])
def test_p06_invalid_stationary_task(beta1, t, mean):
    with pytest.raises(ValueError):
        StationaryGradientTask(beta1=beta1, t=t, gradient_mean=mean)
