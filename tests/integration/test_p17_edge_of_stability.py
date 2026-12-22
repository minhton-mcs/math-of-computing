"""Work package D: P17 edge-of-stability problem contract and adversarial cases."""

from dataclasses import replace
import math
import time

import numpy as np
import pytest

from math_of_computing.core import StepContext
from math_of_computing.landscapes.mlp import MlpLandscape
from math_of_computing.optimizers.rmsprop import RMSProp
from math_of_computing.problems import get_problem
from math_of_computing.problems import p17_edge_of_stability as p17

PROBLEM = get_problem("P17")


@pytest.fixture(scope="module")
def regular():
    task = PROBLEM.generate(0)
    return task, PROBLEM.reference_solution(task)


@pytest.fixture(scope="module")
def adversarial():
    return {case.case_id: case for case in PROBLEM.adversarial_cases()}


def test_registered_metadata() -> None:
    assert isinstance(PROBLEM, p17.P17EdgeOfStability)
    meta = PROBLEM.metadata
    assert (meta.problem_id, meta.owner, meta.kind, meta.status) == ("P17", "D", "anchor", "verified")
    assert meta.invariant_names == ("hvp-eigenvalue", "edge-of-stability", "rmsprop-preconditioned-edge")
    assert meta.optimizers == ("gd", "rmsprop") and meta.landscapes == ("mlp",)


def test_generator_follows_the_documented_configuration() -> None:
    task = PROBLEM.generate(7)
    np.testing.assert_array_equal(task.initial_params, np.random.default_rng(7).normal(0, 0.1, 8))
    np.testing.assert_array_equal(task.inputs[:, 0], np.linspace(-1, 1, 33))
    np.testing.assert_array_equal(task.targets, np.sin(3 * np.linspace(-1, 1, 33)))
    assert (task.learning_rate, task.steps, task.checkpoint_every, task.hidden_width) == (1.0, 1000, 50, 4)
    assert task.checkpoints == tuple(range(0, 1001, 50))
    assert (task.rmsprop_learning_rate, task.rmsprop_rho, task.rmsprop_epsilon) == (0.01, 0.9, 1e-8)
    starts = {PROBLEM.generate(seed).initial_params.tobytes() for seed in range(50)}
    assert len(starts) == 50
    with pytest.raises(ValueError):
        PROBLEM.generate(-1)


def test_regular_reference_passes_and_shows_edge_of_stability(regular) -> None:
    task, reference = regular
    result = PROBLEM.check(reference, task)
    assert result.passed and result.score == 1.0
    assert reference["classification"] == p17.OBSERVED
    assert reference["ratios"][0] < 0.9
    assert 0.9 <= np.median(reference["ratios"][-5:]) <= 1.1
    assert reference["losses"][-1] < reference["losses"][0]
    np.testing.assert_allclose(np.linalg.norm(reference["eigenvectors"], axis=1), 1.0, rtol=1e-12)
    rms = reference["rmsprop"]
    assert rms["classification"] == p17.OBSERVED
    assert 0.9 <= np.median(rms["ratios"][-5:]) <= 1.1
    assert np.mean(rms["losses"][-5:]) < rms["losses"][0]


def test_rmsprop_part_uses_the_registered_optimizer_trajectory(regular) -> None:
    task, reference = regular
    landscape = MlpLandscape(task.inputs, task.targets, task.hidden_width)
    # The checker's inline replay reproduces the RMSProp class bit for bit.
    params, next_avgs = p17._rmsprop_checkpoints(task)
    np.testing.assert_array_equal([landscape.loss(x) for x in params], reference["rmsprop"]["losses"])
    # Checkpoint k is preconditioned by v_{k+1}; at k = 0 that is the state of
    # the first RMSProp step, (1 - rho) g_0^2, not v_0 = 0.
    first = RMSProp(0.01, 0.9, 1e-8).step(
        task.initial_params, {"square_avg": np.zeros(8)}, lambda x, _d: landscape.grad(x),
        StepContext(step=1),
    )
    np.testing.assert_array_equal(next_avgs[0], first.state["square_avg"])
    np.testing.assert_allclose(next_avgs[0], 0.1 * landscape.grad(task.initial_params) ** 2, rtol=1e-15)
    # The symmetric D H D has the eigenvalues of the nonsymmetric P^{-1} H.
    for k in (0, 10, 20):
        h = landscape.hessian(params[k])
        p_diag = np.sqrt(next_avgs[k]) + 1e-8
        top = np.max(np.linalg.eigvals(h / p_diag[:, None]).real)
        np.testing.assert_allclose(reference["rmsprop"]["sharpness"][k], top, rtol=1e-8)


def test_rmsprop_rise_is_measured_after_the_averaging_time() -> None:
    # Without bias correction v_1 = 0.1 g_0^2 inflates r_0 by sqrt(10); seed 7
    # starts far above 1 but is below 0.9 at step 50 and then rises to the edge.
    task = PROBLEM.generate(7)
    reference = PROBLEM.reference_solution(task)["rmsprop"]
    assert p17.rmsprop_rise_index(task.checkpoints, task.rmsprop_rho) == 1
    assert reference["ratios"][0] > 1.0 > 0.9 > reference["ratios"][1]
    assert reference["classification"] == p17.OBSERVED


def test_checker_is_fast_and_independent_of_the_hvp(regular, monkeypatch) -> None:
    task, reference = regular

    def forbidden(*_args, **_kwargs):
        raise AssertionError("checker must not use the HVP estimator path")

    monkeypatch.setattr(MlpLandscape, "hvp", forbidden)
    monkeypatch.setattr(RMSProp, "step", forbidden)
    started = time.perf_counter()
    result = PROBLEM.check(reference, task)
    assert time.perf_counter() - started < 10.0
    assert result.passed


def test_every_incorrect_regular_submission_fails(regular) -> None:
    task, _ = regular
    wrong = PROBLEM.incorrect_submissions(task)
    assert len(wrong) >= 4
    for submission in wrong:
        assert not PROBLEM.check(submission, task).passed


def test_rmsprop_wrong_preconditioning_is_rejected(regular) -> None:
    task, _ = regular
    messages = [
        PROBLEM.check(submission, task).invariants["rmsprop-preconditioned-edge"]
        for submission in PROBLEM.incorrect_submissions(task)
    ]
    eigen_failures = [m for m in messages if "preconditioned eigenpairs" in m.message]
    assert len(eigen_failures) >= 3  # raw lambda_max(H), epsilon inside sqrt, stale v_k


def test_exact_saddle_is_not_applicable(adversarial) -> None:
    task = adversarial["a1-exact-saddle"].task
    reference = PROBLEM.reference_solution(task)
    assert PROBLEM.check(reference, task).passed
    assert reference["classification"] == p17.NOT_APPLICABLE
    np.testing.assert_allclose(reference["sharpness"], 1.0, rtol=1e-9)
    np.testing.assert_allclose(reference["ratios"], 0.05, rtol=1e-9)  # 1 against 2/eta = 20
    np.testing.assert_array_equal(reference["losses"], 0.5)  # GD never moves
    rms = reference["rmsprop"]
    # g = 0 keeps v = 0: P = epsilon I, so lambda(P^-1 H) = 1 / epsilon with nothing moving.
    np.testing.assert_allclose(rms["sharpness"], 1e8, rtol=1e-9)
    np.testing.assert_allclose(rms["ratios"], 5e5, rtol=1e-9)
    np.testing.assert_array_equal(rms["losses"], 0.5)
    assert rms["classification"] == p17.NOT_APPLICABLE
    looks_unstable = {**reference, "rmsprop": {**rms, "classification": p17.NOT_OBSERVED}}
    assert not PROBLEM.check(looks_unstable, task).passed
    for submission in PROBLEM.incorrect_submissions(task):
        assert not PROBLEM.check(submission, task).passed


def test_bad_start_answers_on_the_saddle_are_rejected(adversarial) -> None:
    task = adversarial["a2-saddle-sign-of-top-eigenvalue"].task
    assert task.checkpoints == (0,)
    assert PROBLEM.check(PROBLEM.reference_solution(task), task).passed
    unshifted, magnitude = PROBLEM.incorrect_submissions(task)
    result = PROBLEM.check(unshifted, task)
    assert not result.passed and "not the top" in result.invariants["hvp-eigenvalue"].message
    result = PROBLEM.check(magnitude, task)
    assert not result.passed and "residual" in result.invariants["hvp-eigenvalue"].message


def test_near_saddle_probes_match_independent_scalar_losses(adversarial) -> None:
    task = adversarial["a3-near-saddle-quartic"].task
    reference = PROBLEM.reference_solution(task)
    assert PROBLEM.check(reference, task).passed
    assert reference["classification"] == p17.NOT_APPLICABLE
    np.testing.assert_array_equal(reference["sharpness"], 0.0)
    np.testing.assert_array_equal(reference["rmsprop"]["sharpness"], 0.0)

    def scalar_loss(w, v):
        return ((v * math.tanh(w) - 1.0) ** 2 + (v * math.tanh(2 * w) + 0.5) ** 2) / 4

    expected = [scalar_loss(0.05, v) - scalar_loss(0.0, 0.0) for v in (0.01, -0.01)]
    np.testing.assert_allclose(reference["probe_loss_changes"], expected, rtol=1e-9)
    assert reference["probe_loss_changes"][0] < 0 < reference["probe_loss_changes"][1]
    np.testing.assert_allclose(reference["probe_loss_changes"], [-3.111495e-07, 9.326269e-07], rtol=1e-6)
    for submission in PROBLEM.incorrect_submissions(task):
        assert not PROBLEM.check(submission, task).passed


def test_valid_negative_observation_passes(regular) -> None:
    # A small step never reaches 2/eta within 100 steps: a valid not_observed run.
    task = replace(regular[0], learning_rate=0.1, steps=100, case="small-step")
    reference = PROBLEM.reference_solution(task)
    assert reference["classification"] == p17.NOT_OBSERVED
    assert PROBLEM.check(reference, task).passed


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: [1, 2, 3],
        lambda s: {k: v for k, v in s.items() if k != "losses"},
        lambda s: {**s, "ratios": s["ratios"][:-1]},
        lambda s: {**s, "sharpness": np.full_like(s["sharpness"], np.nan)},
        lambda s: {**s, "losses": ["a"] * len(s["losses"])},
        lambda s: {**s, "losses": [str(v) for v in s["losses"]]},
        lambda s: {**s, "sharpness": s["sharpness"].astype(str)},
        lambda s: {**s, "ratios": np.ones_like(s["ratios"], dtype=bool)},
        lambda s: {**s, "rmsprop": {**s["rmsprop"], "losses": [str(v) for v in s["rmsprop"]["losses"]]}},
        lambda s: {**s, "classification": "maybe"},
        lambda s: {k: v for k, v in s.items() if k != "rmsprop"},
        lambda s: {**s, "rmsprop": {**s["rmsprop"], "classification": "maybe"}},
        lambda s: {**s, "rmsprop": {**s["rmsprop"], "ratios": s["rmsprop"]["ratios"][:-1]}},
    ],
)
def test_malformed_submissions_fail_without_raising(regular, mutate) -> None:
    task, reference = regular
    result = PROBLEM.check(mutate(dict(reference)), task)
    assert not result.passed and result.score == 0.0
    assert set(result.invariants) == {"hvp-eigenvalue", "edge-of-stability", "rmsprop-preconditioned-edge"}


def test_decision_rule_boundaries() -> None:
    losses = np.array([1.0, 0.5, 0.5, 0.5, 0.5, 0.5])
    assert p17.classify(np.array([0.5, 1, 1, 1, 1, 1.1]), losses, False) == p17.OBSERVED
    assert p17.classify(np.array([0.9, 1, 1, 1, 1, 1]), losses, False) == p17.NOT_OBSERVED
    assert p17.classify(np.array([0.5, 1, 1.2, 1.2, 1.2, 1.2]), losses, False) == p17.NOT_OBSERVED
    assert p17.classify(np.array([0.5, 1, 1, 1, 1, 1]), losses[::-1], False) == p17.NOT_OBSERVED
    assert p17.classify(np.array([0.5, 1, 1, 1, 1, 1]), losses, True) == p17.NOT_APPLICABLE
    # Part (b) moves the < 0.9 condition to a later checkpoint.
    late = np.array([6.0, 0.2, 1, 1, 1, 1])
    assert p17.classify(late, losses, False) == p17.NOT_OBSERVED
    assert p17.classify(late, losses, False, rise_index=1) == p17.OBSERVED
    assert p17.classify(np.array([6.0, 0.95, 1, 1, 1, 1]), losses, False, rise_index=1) == p17.NOT_OBSERVED
    # Averaging time 1/(1 - rho): 10 steps for rho = 0.9, 100 for rho = 0.99.
    assert p17.rmsprop_rise_index(range(0, 1001, 50), 0.9) == 1
    assert p17.rmsprop_rise_index(range(0, 1001, 50), 0.99) == 2
    assert p17.rmsprop_rise_index((0, 5), 0.9) == 1  # falls back to the last checkpoint
