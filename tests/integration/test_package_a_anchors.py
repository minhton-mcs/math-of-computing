"""Targeted checks for the Package A anchors P01-P04.

Each named invariant is evaluated on the submitted answer, so a specific wrong
answer must fail the invariant that encodes the violated rule.
"""

import math

import numpy as np
import pytest

from math_of_computing.problems import get_problem


def _case(problem, case_id):
    return next(case.task for case in problem.adversarial_cases() if case.case_id == case_id)


def _failed(result):
    return {name for name, invariant in result.invariants.items() if not invariant.passed}


# Adversarial reference answers (R1, R4)

def test_p01_lecturer_edge_cases_have_exact_answers():
    p01 = get_problem("P01")
    answer = p01.reference_solution(_case(p01, "pdf-kappa-million"))
    assert answer["applicable"] is True
    assert answer["eta_star"] == pytest.approx(2 / 1000001, rel=1e-12)
    assert answer["rho_star"] == pytest.approx(999999 / 1000001, rel=1e-12)
    assert answer["kappa"] == pytest.approx(1e6, rel=1e-12)

    answer = p01.reference_solution(_case(p01, "pdf-mu-zero"))
    assert answer == {
        "applicable": False, "eta_star": None, "rho_star": None, "kappa": None,
        "classification": "not-strongly-convex",
    }


def test_p02_degenerate_and_ill_conditioned_answers():
    p02 = get_problem("P02")
    answer = p02.reference_solution(_case(p02, "kappa-one"))
    assert answer["eta_star"] == pytest.approx(1 / 3, rel=1e-12)
    assert answer["beta_star"] == pytest.approx(0.0, abs=1e-15)
    assert answer["rho_asymptotic"] == pytest.approx(0.0, abs=1e-15)

    answer = p02.reference_solution(_case(p02, "kappa-million"))
    assert answer["rho_asymptotic"] == pytest.approx(999 / 1001, rel=1e-12)
    assert answer["beta_star"] == pytest.approx((999 / 1001) ** 2, rel=1e-12)
    assert answer["eta_star"] == pytest.approx(4 / 1001**2, rel=1e-12)


def test_p03_boundary_and_unexcited_answers():
    p03 = get_problem("P03")
    answer = p03.reference_solution(_case(p03, "exact-boundary"))
    assert answer["classification"] == "boundary"
    assert answer["unstable_mode_excited"] is True
    assert answer["spectral_radius"] == pytest.approx(1.0, abs=1e-12)

    answer = p03.reference_solution(_case(p03, "unexcited-unstable"))
    assert answer["classification"] == "unstable"
    assert answer["unstable_mode_excited"] is False
    assert answer["spectral_radius"] == pytest.approx(1.2, rel=1e-12)


def test_p04_flat_direction_and_excessive_step_answers():
    p04 = get_problem("P04")
    assert p04.reference_solution(_case(p04, "psd-flat-direction"))["guaranteed"] is True
    assert p04.reference_solution(_case(p04, "step-too-large"))["guaranteed"] is False


# Each invariant rejects the answer that breaks its rule (R2, R3)

def test_p01_invariants_use_the_submitted_step():
    p01 = get_problem("P01")
    task = p01.generate(0)
    reference = p01.reference_solution(task)
    L = float(np.max(np.diag(task["H"])))
    naive = {**reference, "eta_star": 1.0 / L}
    result = p01.check(naive, task)
    assert not result.passed
    assert {"minimax-eigenmodes", "one-step-contraction", "spectral-radius"} <= _failed(result)
    assert "stable-step" not in _failed(result)

    unstable = {**reference, "eta_star": 2.0 / L}
    assert "stable-step" in _failed(p01.check(unstable, task))


def test_p02_gd_parameters_fail_the_momentum_invariants():
    p02 = get_problem("P02")
    task = p02.generate(0)
    mu, L = np.diag(task["H"])
    gd = {"eta_star": 2 / (mu + L), "beta_star": 0.0, "rho_asymptotic": (L - mu) / (L + mu)}
    failed = _failed(p02.check(gd, task))
    # With beta = 0 the endpoint roots do have modulus |1 - eta*lambda| = rho_GD,
    # so only the Polyak and acceleration invariants can expose this answer.
    assert {"polyak-parameters", "accelerated-rate"} <= failed
    assert "characteristic-roots" not in failed


def test_p02_beta_must_be_the_square_of_the_submitted_rate():
    """Regression: polyak-parameters used to compare the reference with itself."""
    p02 = get_problem("P02")
    task = p02.generate(3)
    reference = p02.reference_solution(task)
    unsquared = {**reference, "beta_star": reference["rho_asymptotic"]}
    assert "polyak-parameters" in _failed(p02.check(unsquared, task))


def test_p03_label_flag_and_radius_are_each_checked():
    p03 = get_problem("P03")
    task = p03.generate(0)
    reference = p03.reference_solution(task)

    failed = _failed(p03.check({**reference, "classification": "contractive"}, task))
    assert {"spectral-threshold", "boundary-vs-trajectory"} <= failed

    failed = _failed(p03.check({**reference, "unstable_mode_excited": False}, task))
    assert {"excited-mode", "boundary-vs-trajectory"} <= failed

    wrong_radius = {**reference, "spectral_radius": reference["spectral_radius"] - 0.05}
    assert _failed(p03.check(wrong_radius, task)) == {
        "answer-spectral_radius", "boundary-vs-trajectory"
    }

    wrong_threshold = {**reference, "eta_critical": 1.0 / float(np.max(np.diag(task["H"])))}
    assert "spectral-threshold" in _failed(p03.check(wrong_threshold, task))


def test_p03_unexcited_case_rejects_a_divergence_claim():
    p03 = get_problem("P03")
    task = _case(p03, "unexcited-unstable")
    reference = p03.reference_solution(task)
    failed = _failed(p03.check({**reference, "unstable_mode_excited": True}, task))
    assert {"excited-mode", "boundary-vs-trajectory"} <= failed


def test_p04_guarantee_flag_drives_the_inequalities():
    p04 = get_problem("P04")
    task = p04.generate(0)
    reference = p04.reference_solution(task)
    failed = _failed(p04.check({**reference, "guaranteed": False}, task))
    # eta = 0.8/L satisfies the premise, so denying it fails descent-bound. The loss
    # still decreases, and a false flag never claims an increase.
    assert failed == {"answer-guaranteed", "descent-bound"}

    task = _case(p04, "step-too-large")
    reference = p04.reference_solution(task)
    failed = _failed(p04.check({**reference, "guaranteed": True}, task))
    assert {"descent-bound", "monotone-or-counterexample"} <= failed


# Malformed answers fail without raising (R2)

MALFORMED = (
    None,
    {},
    "answer",
    {"eta_star": math.nan, "rho_star": math.inf, "beta_star": -1.0},
    {"eta_star": True, "rho_asymptotic": "0.5", "guaranteed": 1},
)


@pytest.mark.parametrize("problem_id", ["P01", "P02", "P03", "P04"])
@pytest.mark.parametrize("submission", MALFORMED)
def test_malformed_submissions_fail_cleanly(problem_id, submission):
    problem = get_problem(problem_id)
    tasks = [problem.generate(0)] + [case.task for case in problem.adversarial_cases()]
    for task in tasks:
        result = problem.check(submission, task)
        assert not result.passed
        assert 0.0 <= result.score < 1.0
        assert set(problem.metadata.invariant_names) <= set(result.invariants)


# Text and bool values are malformed even when they spell the right number (R2)

def _as_text(answer):
    return {
        key: str(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else value
        for key, value in answer.items()
    }


@pytest.mark.parametrize("problem_id", ["P01", "P02", "P03", "P04"])
def test_text_numbers_fail_every_regular_and_adversarial_case(problem_id):
    problem = get_problem(problem_id)
    tasks = [problem.generate(0)] + [case.task for case in problem.adversarial_cases()]
    for task in tasks:
        reference = problem.reference_solution(task)
        text = _as_text(reference)
        if text == reference:
            continue  # no numeric field to spell as text (P01 mu=0)
        result = problem.check(text, task)
        assert not result.passed
        assert any(name.startswith("answer-") for name in _failed(result))


def test_p04_text_fields_fail():
    p04 = get_problem("P04")
    task = p04.generate(0)
    reference = p04.reference_solution(task)
    text = {"L": str(reference["L"]), "eta": str(reference["eta"]), "guaranteed": True}
    assert _failed(p04.check(text, task)) == {"answer-L", "answer-eta"}


def test_bool_does_not_count_as_a_number():
    p01 = get_problem("P01")
    task = _case(p01, "pdf-kappa-million")
    assert "answer-applicable" in _failed(p01.check({**p01.reference_solution(task), "applicable": 1}, task))


# P01 mu = 0: the named invariants grade the submission (R3)

@pytest.mark.parametrize(("change", "expected"), [
    ({"applicable": True}, {"minimax-eigenmodes"}),
    ({"eta_star": 2.0}, {"minimax-eigenmodes"}),
    ({"kappa": math.inf}, {"minimax-eigenmodes"}),
    ({"rho_star": 1.0}, {"one-step-contraction"}),
    ({"classification": "strongly-convex"}, {"one-step-contraction"}),
])
def test_p01_degenerate_invariants_read_the_submission(change, expected):
    p01 = get_problem("P01")
    task = _case(p01, "pdf-mu-zero")
    reference = p01.reference_solution(task)
    assert p01.check(reference, task).passed
    failed = _failed(p01.check({**reference, **change}, task))
    assert expected <= failed
    assert not ({"minimax-eigenmodes", "one-step-contraction"} - expected) & failed


def test_p01_degenerate_missing_fields_fail_both_invariants():
    p01 = get_problem("P01")
    task = _case(p01, "pdf-mu-zero")
    assert {"minimax-eigenmodes", "one-step-contraction"} <= _failed(p01.check({}, task))
