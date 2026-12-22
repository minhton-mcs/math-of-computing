"""Work package E: P19 stationary SGD covariance (problem, wrapper, experiment)."""

from __future__ import annotations

import time
import warnings

import numpy as np
import pytest

from math_of_computing.core import Landscape
from math_of_computing.landscapes import iter_landscapes
from math_of_computing.landscapes.quadratic import StochasticQuadratic
from math_of_computing.problems import get_problem
from math_of_computing.problems.p19_sgd_covariance import (
    FINITE,
    HEAVY_TAILED,
    UNSTABLE,
    P19SGDCovariance,
    _task,
)
from math_of_computing.verification import check_gradient

PROBLEM = P19SGDCovariance()


def test_p19_is_registered_as_a_verified_anchor() -> None:
    registered = get_problem("P19")
    assert isinstance(registered, P19SGDCovariance)
    meta = registered.metadata
    assert (meta.kind, meta.owner, meta.status) == ("anchor", "E", "verified")
    assert meta.optimizers == ("sgd",) and meta.landscapes == ("quadratic",)


def test_fifty_deterministic_regular_instances_share_one_solution_structure() -> None:
    tasks = [PROBLEM.generate(seed) for seed in range(PROBLEM.metadata.regular_instances)]
    assert len(tasks) == 50
    for seed, task in enumerate(tasks):
        again = PROBLEM.generate(seed)
        np.testing.assert_array_equal(task["H"], again["H"])
        assert task["batch_size"] > 1 and task["noise_model"] == "gaussian"
        assert np.all(np.linalg.eigvalsh(task["H"]) > 0)
        assert np.all(np.linalg.eigvalsh(task["noise_cov"]) > 0)
        assert PROBLEM.check(PROBLEM.reference_solution(task), task).diagnostics["spectral_radius"] < 0.99
        assert PROBLEM.reference_solution(task)["classification"] == FINITE
    assert len({task["H"].tobytes() for task in tasks}) == 50


def test_reference_passes_every_regular_case_with_all_invariants_and_fast() -> None:
    for seed in range(50):
        task = PROBLEM.generate(seed)
        started = time.perf_counter()
        result = PROBLEM.check(PROBLEM.reference_solution(task), task)
        assert time.perf_counter() - started < 10.0
        assert result.passed and result.score == 1.0
        assert set(PROBLEM.metadata.invariant_names) <= set(result.invariants)
        assert result.invariants["stationary-covariance"].actual < 1e-12


@pytest.mark.parametrize("case_id, expected", [
    ("pdf-cauchy-heavy-tailed", HEAVY_TAILED),
    ("stability-boundary-eta-2-over-L", UNSTABLE),
    ("singular-hessian-random-walk", UNSTABLE),
    ("near-boundary-ill-conditioned", FINITE),
])
def test_adversarial_cases_have_explicit_answers(case_id, expected) -> None:
    case = {c.case_id: c for c in PROBLEM.adversarial_cases()}[case_id]
    reference = PROBLEM.reference_solution(case.task)
    assert reference["classification"] == expected
    assert (reference["sigma"] is None) == (expected != FINITE)
    assert PROBLEM.check(reference, case.task).passed
    for wrong in PROBLEM.incorrect_submissions(case.task):
        assert not PROBLEM.check(wrong, case.task).passed


def test_cauchy_scale_used_as_a_variance_is_rejected() -> None:
    task = {c.case_id: c for c in PROBLEM.adversarial_cases()}["pdf-cauchy-heavy-tailed"].task
    forced = np.array([[0.25 / (1.0 - 0.25)]])  # eta^2 * scale / (1 - a^2)
    assert not PROBLEM.check({"classification": FINITE, "sigma": forced}, task).passed
    assert not PROBLEM.check({"classification": HEAVY_TAILED, "sigma": forced}, task).passed


def test_named_wrong_answers_fail_on_every_regular_seed() -> None:
    for seed in range(50):
        task = PROBLEM.generate(seed)
        for wrong in PROBLEM.incorrect_submissions(task):
            result = PROBLEM.check(wrong, task)
            assert not result.passed and result.score < 1.0


def test_checker_never_raises_on_malformed_submissions() -> None:
    task = PROBLEM.generate(0)
    n = task["H"].shape[0]
    for junk in (None, 3, {}, {"classification": FINITE}, {"classification": FINITE, "sigma": np.full((n, n), np.nan)},
                 {"classification": FINITE, "sigma": np.eye(n + 1)}, {"classification": FINITE, "sigma": np.zeros((n, n))}):
        assert not PROBLEM.check(junk, task).passed


def test_text_and_bool_covariances_are_malformed() -> None:
    task = PROBLEM.generate(0)
    reference = PROBLEM.reference_solution(task)
    assert PROBLEM.check(reference, task).passed
    for sigma in (reference["sigma"].astype(str), [[str(v) for v in row] for row in reference["sigma"]],
                  np.eye(task["H"].shape[0], dtype=bool)):
        result = PROBLEM.check({**reference, "sigma": sigma}, task)
        assert not result.passed and result.score < 1.0


def test_check_does_not_mutate_task() -> None:
    task = PROBLEM.generate(3)
    before = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in task.items()}
    PROBLEM.check(PROBLEM.reference_solution(task), task)
    for key, value in before.items():
        np.testing.assert_array_equal(task[key], value)


@pytest.mark.parametrize("H, eta, batch", [
    (np.diag([1.0, 2.0]), 0.3, 4),       # stable, eta*lambda < 1
    (np.diag([0.5, 4.0]), 0.45, 2),      # stable with an oscillating fast mode
    ([[1.0]], 0.5, 1),                   # scalar
])
def test_zero_noise_accepts_the_exact_zero_covariance_without_warnings(H, eta, batch) -> None:
    n = np.asarray(H).shape[0]
    task = _task("zero-noise", H, np.zeros((n, n)), eta, batch)
    with warnings.catch_warnings():
        warnings.simplefilter("error")    # any divide/invalid RuntimeWarning fails the test
        reference = PROBLEM.reference_solution(task)
        assert reference["classification"] == FINITE
        np.testing.assert_array_equal(reference["sigma"], np.zeros((n, n)))
        result = PROBLEM.check({"classification": FINITE, "sigma": np.zeros((n, n))}, task)
        assert result.passed and result.score == 1.0
        for name in ("lyapunov-residual", "stationary-covariance", "symmetric-psd"):
            assert result.invariants[name].actual == 0.0
        assert PROBLEM.check(reference, task).passed
        # A nonzero matrix is wrong when there is no noise.
        for wrong in (np.eye(n), 1e-6 * np.eye(n), -np.eye(n)):
            assert not PROBLEM.check({"classification": FINITE, "sigma": wrong}, task).passed
        assert not PROBLEM.check({"classification": UNSTABLE, "sigma": None}, task).passed


def test_zero_noise_does_not_change_boundary_or_cauchy_classifications() -> None:
    cases = {c.case_id: c.task for c in PROBLEM.adversarial_cases()}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for case_id, expected in (("stability-boundary-eta-2-over-L", UNSTABLE),
                                  ("singular-hessian-random-walk", UNSTABLE),
                                  ("pdf-cauchy-heavy-tailed", HEAVY_TAILED)):
            task = dict(cases[case_id], noise_cov=np.zeros_like(cases[case_id]["noise_cov"]))
            n = task["H"].shape[0]
            assert PROBLEM.reference_solution(task) == {"classification": expected, "sigma": None}
            assert PROBLEM.check({"classification": expected, "sigma": None}, task).passed
            # Sigma = 0 also solves the boundary equation when C = 0, but it is not unique,
            # so the label still must be the non-finite one and a number is still rejected.
            assert not PROBLEM.check({"classification": FINITE, "sigma": np.zeros((n, n))}, task).passed
            assert not PROBLEM.check({"classification": expected, "sigma": np.zeros((n, n))}, task).passed


# ---------------------------------------------------------------- stochastic wrapper

def test_stochastic_quadratic_is_an_unregistered_landscape_with_exact_gradients() -> None:
    wrapper = StochasticQuadratic(np.diag([1.0, 4.0]), noise_cov=np.eye(2), batch_size=3)
    assert isinstance(wrapper, Landscape)
    assert "stochastic-quadratic" not in {l.name for l in iter_landscapes()}
    for case in wrapper.gradient_check_cases():
        assert check_gradient(wrapper.loss, wrapper.grad, case.params, case.context).passed
    x, xi = np.array([1.0, -1.0]), np.array([0.2, 0.3])
    np.testing.assert_allclose(wrapper.grad(x, xi), wrapper.H @ x + xi)


def test_minibatch_noise_has_covariance_c_over_b() -> None:
    C = np.array([[2.0, 0.5], [0.5, 1.0]])
    wrapper = StochasticQuadratic(np.eye(2), noise_cov=C, batch_size=4)
    rng = np.random.default_rng(0)
    draws = np.array([wrapper.sample_noise(rng, t) for t in range(20_000)])
    np.testing.assert_allclose(np.cov(draws.T), C / 4, atol=0.02)


def test_wrapper_rejects_invalid_configuration() -> None:
    with pytest.raises(ValueError):
        StochasticQuadratic(np.eye(2), noise_cov=np.eye(3))
    with pytest.raises(ValueError):
        StochasticQuadratic(np.eye(2), batch_size=0)
    with pytest.raises(ValueError):
        StochasticQuadratic(np.eye(2), noise_model="laplace")


# ---------------------------------------------------------------- experiment

def test_experiment_sgd_covariance_matches_lyapunov_not_continuous_approx() -> None:
    from math_of_computing.experiments.p19_sgd_covariance import P19Experiment

    metrics = P19Experiment(steps=20_000).run(0).metrics
    assert metrics["rel_error_lyapunov"] < 0.05
    assert metrics["rel_error_continuous"] > 0.2
