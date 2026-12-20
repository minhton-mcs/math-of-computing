import json
from dataclasses import asdict

import numpy as np
import pytest

from math_of_computing.core import StepContext
from math_of_computing.landscapes.logistic_regression import LogisticRegressionLandscape
from math_of_computing.optimizers.adagrad import AdaGrad
from math_of_computing.optimizers.adam import Adam
from math_of_computing.optimizers.adamw import AdamW
from math_of_computing.problems.p06_adam_bias import P06AdamBias


@pytest.mark.parametrize("adapter", [AdaGrad, Adam, AdamW])
def test_optimizer_forwards_validated_inputs_and_owns_the_result(adapter, monkeypatch):
    optimizer = adapter(learning_rate=0.1)
    params = np.array([1.0, 2.0])
    state = optimizer.initialize(params)
    gradient = np.array([3.0, 4.0])
    frozen_data = object()

    def gradient_fn(x, data):
        assert data is frozen_data
        x.fill(0.0)
        return gradient

    def update(x, g, buffers, learning_rate, step):
        np.testing.assert_array_equal(x, [1.0, 2.0])
        assert learning_rate == 0.2
        assert step == 1
        g.fill(0.0)
        for buffer in buffers.values():
            buffer.fill(1.0)
        return x, buffers

    monkeypatch.setattr(optimizer, "_update", update)
    result = optimizer.step(
        params, state, gradient_fn, StepContext(1, frozen_data), {"learning_rate": 0.2}
    )
    assert optimizer.learning_rate == 0.1
    assert state["step"] == 0
    assert result.state["step"] == 1
    assert result.params.dtype == np.float64
    assert not np.shares_memory(result.params, params)
    np.testing.assert_array_equal(params, [1.0, 2.0])
    np.testing.assert_array_equal(gradient, [3.0, 4.0])
    for key in state.keys() - {"step"}:
        np.testing.assert_array_equal(state[key], [0.0, 0.0])
        np.testing.assert_array_equal(result.state[key], [1.0, 1.0])


@pytest.mark.parametrize("adapter, squared_buffer", [
    (AdaGrad, "sum_squares"), (Adam, "v"), (AdamW, "v"),
])
def test_optimizer_rejects_invalid_inputs_before_the_update(adapter, squared_buffer):
    with pytest.raises(ValueError, match="eps"):
        adapter(eps=0)
    optimizer = adapter()
    params = np.zeros(2)
    state = optimizer.initialize(params)
    with pytest.raises(ValueError, match="float64"):
        optimizer.initialize(params.astype(np.float32))
    with pytest.raises(ValueError, match="non-negative"):
        invalid_state = {**state, squared_buffer: np.full(2, -1.0)}
        optimizer.step(params, invalid_state, np.zeros_like, StepContext(1))
    with pytest.raises(ValueError, match="step"):
        optimizer.step(params, state, np.zeros_like, StepContext(2))
    with pytest.raises(ValueError, match="action"):
        optimizer.step(params, state, np.zeros_like, StepContext(1), {"beta1": 0.5})
    with pytest.raises(ValueError, match="gradient shape"):
        optimizer.step(params, state, lambda x, data: np.zeros(1), StepContext(1))


def test_logistic_regression_validates_data_and_parameters(monkeypatch):
    with pytest.raises(ValueError, match="binary"):
        LogisticRegressionLandscape(np.ones((2, 2)), np.array([0.0, 2.0]))
    with pytest.raises(ValueError, match="finite"):
        LogisticRegressionLandscape(np.array([[np.inf]]), np.array([0.0]))
    features, labels = np.ones((2, 2)), np.array([0.0, 1.0])
    landscape = LogisticRegressionLandscape(features, labels)
    features.fill(0.0)
    labels.fill(0.0)
    np.testing.assert_array_equal(landscape._features, np.ones((2, 2)))
    np.testing.assert_array_equal(landscape._labels, [0.0, 1.0])
    with pytest.raises(ValueError, match="seed"):
        landscape.initialize(-1)
    with pytest.raises(ValueError, match="shape"):
        landscape.loss(np.zeros(2))
    monkeypatch.setattr(landscape, "_grad", lambda params: np.full(3, np.nan))
    with pytest.raises(ValueError, match="finite"):
        landscape.grad(np.zeros(3))


@pytest.mark.parametrize("submission", [
    None,
    {},
    {"expected_m": float("nan"), "expected_m_corrected": 1.0},
    {"expected_m": 1.0, "expected_m_corrected": True},
])
def test_p06_rejects_malformed_submissions_with_serializable_results(submission):
    problem = P06AdamBias()
    result = problem.check(submission, task=None)
    assert not result.passed
    assert result.score == 0.0
    assert set(result.invariants) == set(problem.metadata.invariant_names)
    assert all(not invariant.passed for invariant in result.invariants.values())
    json.dumps(asdict(result), allow_nan=False)


def test_p06_passes_finite_fields_to_the_grading_method(monkeypatch):
    problem = P06AdamBias()
    task = object()

    def check_expectations(submission, received_task, *, started):
        assert received_task is task
        assert started > 0
        assert submission == {"expected_m": 1.0, "expected_m_corrected": 2.0}
        return problem._invalid_submission(started, "grading fixture")

    monkeypatch.setattr(problem, "_check_expectations", check_expectations)
    result = problem.check({"expected_m": 1, "expected_m_corrected": np.float64(2)}, task)
    assert result.invariants["uncorrected-expectation"].message == "grading fixture"


def test_p06_two_step_changing_mean_grades_both_invariants():
    problem = P06AdamBias()
    case = next(
        case for case in problem.adversarial_cases()
        if case.case_id == "two-step-changing-mean"
    )
    assert problem.reference_solution(case.task) == {
        "expected_m": 1.0,
        "expected_m_corrected": 4.0 / 3.0,
    }
    correct = problem.check({"expected_m": 1.0, "expected_m_corrected": 4.0 / 3.0}, case.task)
    assert correct.passed
    assert correct.score == 1.0

    shortcut = problem.check({"expected_m": 1.0, "expected_m_corrected": 1.0}, case.task)
    assert not shortcut.passed
    assert shortcut.score == 0.5
    assert shortcut.invariants["uncorrected-expectation"].passed
    assert not shortcut.invariants["bias-corrected-mean"].passed
