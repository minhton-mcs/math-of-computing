"""Integration tests for P12: AMSGrad Theorem 4 regret & Lemma 2 bounds."""

from __future__ import annotations

import math

import numpy as np

from math_of_computing.core import StepContext
from math_of_computing.optimizers.amsgrad import AMSGrad
from math_of_computing.problems import get_problem
from math_of_computing.problems.p12_amsgrad_regret import (
    P12AmsgradRegret,
    _hindsight_box_minimizer,
)


def _solve_via_amsgrad_adapter(task: dict) -> dict:
    """Solve a P12 task using the registered AMSGrad optimizer adapter."""
    dim = int(task["dim"])
    horizon = int(task["horizon"])
    radius = float(task["radius"])
    alpha = float(task["alpha"])
    beta1 = float(task["beta1"])
    lam = float(task["lam"])
    beta2 = float(task["beta2"])
    eps = float(task["eps"])
    linear_terms = task["linear_terms"]
    quad_terms = task["quad_terms"]

    gamma = beta1 / math.sqrt(beta2)
    theorem_applies = bool(
        alpha > 0.0
        and 0.0 <= beta1 < 1.0
        and 0.0 < beta2 < 1.0
        and 0.0 < lam <= 1.0
        and gamma < 1.0
        and np.all(quad_terms >= 0.0)
    )

    x_star, total_a, total_q = _hindsight_box_minimizer(linear_terms, quad_terms, radius)
    optimal_loss = float(np.dot(total_a, x_star) + 0.5 * np.dot(total_q, x_star**2))

    optimizer = AMSGrad(
        learning_rate=alpha,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        variant="reddi-original",
    )
    x = task["x1"].copy()
    state = optimizer.initialize(x)

    cum_loss = 0.0
    grad_sq_sums = np.zeros(dim, dtype=np.float64)
    lemma2_lhs = 0.0
    middle_sum = 0.0

    for t in range(1, horizon + 1):
        a_t = linear_terms[t - 1]
        q_t = quad_terms[t - 1]
        cum_loss += float(np.dot(a_t, x) + 0.5 * np.dot(q_t, x**2))

        g_t = a_t + q_t * x
        grad_sq_sums += g_t * g_t

        alpha_t = alpha / math.sqrt(t)
        beta1_t = beta1 * (lam ** (t - 1))
        res = optimizer.step(
            x,
            state,
            lambda p, _d, a=a_t, q=q_t: a + q * p,
            StepContext(step=t),
            action={"learning_rate": alpha_t, "beta1": beta1_t},
        )
        m_t = res.state["m"]
        sqrt_v_hat = np.sqrt(res.state["v_hat"])
        if theorem_applies:
            lemma2_lhs += float(alpha_t * np.sum((m_t**2) / (sqrt_v_hat + eps)))
            middle_sum += float(beta1_t * np.sum(sqrt_v_hat) / alpha_t)

        x = np.clip(res.params, -radius, radius).astype(np.float64)
        state = res.state

    regret = cum_loss - optimal_loss
    if not theorem_applies:
        return {
            "theorem_applies": False,
            "gamma": gamma,
            "x_star": x_star,
            "regret": regret,
            "lemma2_lhs": None,
            "lemma2_bound": None,
            "theorem4_bound": None,
        }

    d_inf = 2.0 * radius
    grad_l2_sum = float(np.sum(np.sqrt(grad_sq_sums)))
    lemma2_bound = (
        alpha
        * math.sqrt(1.0 + math.log(horizon))
        / ((1.0 - beta1) * (1.0 - gamma) * math.sqrt(1.0 - beta2))
        * grad_l2_sum
    )
    term1 = (
        (d_inf**2)
        * math.sqrt(horizon)
        / (2.0 * alpha * (1.0 - beta1))
        * float(np.sum(np.sqrt(state["v_hat"])))
    )
    term2 = (d_inf**2) / (2.0 * (1.0 - beta1)) * middle_sum
    term3 = lemma2_bound / (1.0 - beta1)
    return {
        "theorem_applies": True,
        "gamma": gamma,
        "x_star": x_star,
        "regret": regret,
        "lemma2_lhs": lemma2_lhs,
        "lemma2_bound": lemma2_bound,
        "theorem4_bound": term1 + term2 + term3,
    }


def test_p12_is_registered_and_matches_amsgrad_adapter() -> None:
    problem = get_problem("P12")
    assert isinstance(problem, P12AmsgradRegret)
    assert problem.metadata.status == "implemented"

    for seed in (0, 12, 33, 49):
        task = problem.generate(seed)
        submission = _solve_via_amsgrad_adapter(task)
        result = problem.check(submission, task)
        assert result.passed, f"seed {seed} failed: {result}"
        assert submission["lemma2_lhs"] <= submission["lemma2_bound"]
        assert submission["regret"] <= submission["theorem4_bound"]


def test_p12_adversarial_cases_and_gamma_breakdown() -> None:
    problem = get_problem("P12")
    cases = {case.case_id: case for case in problem.adversarial_cases()}

    for case_id, case in cases.items():
        submission = _solve_via_amsgrad_adapter(case.task)
        result = problem.check(submission, case.task)
        assert result.passed, f"{case_id} failed: {result}"

    for bad_gamma in ("gamma-equals-one", "gamma-exceeds-one"):
        ref = problem.reference_solution(cases[bad_gamma].task)
        assert ref["theorem_applies"] is False
        assert ref["lemma2_bound"] is None
        assert ref["theorem4_bound"] is None


def test_p12_rejects_malformed_and_incorrect_submissions() -> None:
    problem = get_problem("P12")
    task = problem.generate(0)

    for wrong in problem.incorrect_submissions(task):
        result = problem.check(wrong, task)
        assert not result.passed

    for bad in (None, [], {"theorem_applies": True, "gamma": float("nan")}):
        result = problem.check(bad, task)
        assert not result.passed
        assert result.score == 0.0
