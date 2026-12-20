"""Integration tests for P13: weighted vs. Euclidean projection (Lemma 4)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from math_of_computing.core import StepContext
from math_of_computing.optimizers.amsgrad import AMSGrad
from math_of_computing.problems import get_problem
from math_of_computing.problems.p13_weighted_projection import P13WeightedProjection


def test_p13_is_registered_and_exposes_euclidean_violations() -> None:
    problem = get_problem("P13")
    assert isinstance(problem, P13WeightedProjection)
    assert problem.metadata.status == "implemented"

    violations = 0
    for seed in range(problem.metadata.regular_instances):
        task = problem.generate(seed)
        ref = problem.reference_solution(task)
        result = problem.check(ref, task)
        assert result.passed, f"seed {seed} failed: {result}"
        assert ref["ratio_weighted"] <= 1.0 + 1e-12
        if ref["euclidean_violates_lemma4"]:
            violations += 1

    # At least half of the 50 regular instances expose Euclidean Lemma 4 violations
    assert violations >= 25


def test_p13_matches_independent_slsqp_on_amsgrad_generated_metric() -> None:
    # Generate Q = sqrt(v_hat) and unprojected y directly from registered AMSGrad
    optimizer = AMSGrad(learning_rate=0.8, beta1=0.5, beta2=0.9, eps=1e-12)
    x = np.array([0.3, 0.2, -0.1], dtype=np.float64)
    state = optimizer.initialize(x)
    g1 = np.array([50.0, -0.5, 10.0], dtype=np.float64)
    g2 = np.array([1.0, -4.0, 0.2], dtype=np.float64)

    res1 = optimizer.step(x, state, lambda _p, _d: g1, StepContext(step=1))
    res2 = optimizer.step(res1.params, res1.state, lambda _p, _d: g2, StepContext(step=2))

    q = np.sqrt(res2.state["v_hat"])
    y = res2.params * 3.0  # Push outside unit ball
    x_star = np.array([0.8, 0.0, 0.0], dtype=np.float64)
    task = {
        "domain": "l2_ball",
        "radius": 1.0,
        "q": q,
        "y": y,
        "x_star": x_star,
    }

    problem = get_problem("P13")
    ref = problem.reference_solution(task)
    assert problem.check(ref, task).passed

    # Cross-check against generic constrained optimizer (SLSQP)
    opt = minimize(
        lambda u: 0.5 * float(np.dot(q, (u - y) ** 2)),
        x0=ref["u_euclidean"],
        jac=lambda u: q * (u - y),
        constraints={"type": "ineq", "fun": lambda u: 1.0 - float(np.dot(u, u))},
        method="SLSQP",
        options={"ftol": 1e-13, "maxiter": 200},
    )
    assert opt.success
    np.testing.assert_allclose(ref["u_weighted"], opt.x, rtol=1e-5, atol=1e-6)


def test_p13_adversarial_cases_and_rejections() -> None:
    problem = get_problem("P13")
    cases = {case.case_id: case for case in problem.adversarial_cases()}

    for case_id, case in cases.items():
        ref = problem.reference_solution(case.task)
        result = problem.check(ref, case.task)
        assert result.passed, f"{case_id} failed: {result}"

    aniso = problem.reference_solution(cases["anisotropic-l2-ball-violation"].task)
    assert aniso["euclidean_violates_lemma4"] is True
    assert aniso["ratio_euclidean"] > 1.1
    assert aniso["ratio_weighted"] <= 1.0

    box = problem.reference_solution(cases["box-domain-decoupling"].task)
    assert box["euclidean_violates_lemma4"] is False
    np.testing.assert_allclose(box["u_weighted"], box["u_euclidean"], atol=1e-12)

    non_pd = problem.reference_solution(cases["non-pd-metric"].task)
    assert non_pd["lemma4_applies"] is False
    assert non_pd["u_weighted"] is None

    task0 = problem.generate(0)
    for wrong in problem.incorrect_submissions(task0):
        assert not problem.check(wrong, task0).passed
    for bad in (None, {}, {"lemma4_applies": True}):
        result = problem.check(bad, task0)
        assert not result.passed
        assert result.score == 0.0
