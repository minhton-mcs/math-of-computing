"""Integration tests for P10: AMSGrad monotonicity & spike lock-in."""

from __future__ import annotations

import math

import numpy as np

from math_of_computing.core import StepContext
from math_of_computing.optimizers import get_optimizer
from math_of_computing.optimizers.amsgrad import AMSGrad
from math_of_computing.problems import get_problem
from math_of_computing.problems.p10_amsgrad_monotonicity import P10AmsgradMonotonicity


def _solve_via_amsgrad_adapter(task: dict) -> dict:
    """Solve a P10 task using the registered AMSGrad optimizer adapter."""
    dim = int(task["dim"])
    horizon = int(task["horizon"])
    alpha = float(task["alpha"])
    beta1 = float(task["beta1"])
    beta2 = float(task["beta2"])
    eps = float(task["eps"])
    schedule = str(task["schedule"])
    x = task["x1"].copy()
    spike = task["spike"]
    tail = task["tail"]

    optimizer = AMSGrad(
        learning_rate=alpha,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        variant="reddi-original",
    )
    state = optimizer.initialize(x)

    inv_lr_history: list[np.ndarray] = []
    for t in range(1, horizon + 1):
        if schedule == "sqrt_decay":
            alpha_t = alpha / math.sqrt(t)
        elif schedule == "constant":
            alpha_t = alpha
        else:
            alpha_t = alpha * math.sqrt(t)
        grad_t = spike if t == 1 else tail
        res = optimizer.step(
            x,
            state,
            lambda _p, _d, g=grad_t: g.copy(),
            StepContext(step=t),
            action={"learning_rate": alpha_t},
        )
        inv_lr_history.append(res.diagnostics["inv_lr_scale"])
        x, state = res.params, res.state

    inv_lr = np.stack(inv_lr_history, axis=0)
    gamma_diff = inv_lr[1:] - inv_lr[:-1]
    min_per_step = np.min(gamma_diff, axis=1)
    min_gamma = float(np.min(min_per_step))
    violations = np.flatnonzero(min_per_step < -1e-12)

    c_crit = np.sqrt(1.0 - beta2) * spike
    locked = [bool(spike[i] > 0.0 and abs(tail[i]) <= c_crit[i]) for i in range(dim)]
    return {
        "gamma_psd": bool(violations.size == 0),
        "first_violation_step": int(violations[0] + 1) if violations.size > 0 else None,
        "c_crit": c_crit.astype(np.float64),
        "locked": locked,
        "v_hat_final": state["v_hat"].copy(),
        "x_final": x.copy(),
        "min_gamma": min_gamma,
    }


def test_p10_is_registered_and_matches_amsgrad_adapter() -> None:
    problem = get_problem("P10")
    assert isinstance(problem, P10AmsgradMonotonicity)
    assert problem.metadata.status == "implemented"
    assert get_optimizer("amsgrad").name == "amsgrad"

    for seed in (0, 7, 25, 49):
        task = problem.generate(seed)
        adapter_submission = _solve_via_amsgrad_adapter(task)
        result = problem.check(adapter_submission, task)
        assert result.passed, f"seed {seed} failed: {result}"
        assert result.score == 1.0


def test_p10_adversarial_cases_pass_with_amsgrad_adapter() -> None:
    problem = get_problem("P10")
    cases = {case.case_id: case for case in problem.adversarial_cases()}

    assert "increasing-step-size" in cases
    assert "zero-gradients-with-eps" in cases
    assert "extreme-spike-beta2-near-1" in cases

    for case_id, case in cases.items():
        submission = _solve_via_amsgrad_adapter(case.task)
        result = problem.check(submission, case.task)
        assert result.passed, f"{case_id} failed: {result}"

    inc_ref = problem.reference_solution(cases["increasing-step-size"].task)
    assert inc_ref["gamma_psd"] is False
    assert inc_ref["first_violation_step"] == 1


def test_p10_rejects_malformed_and_incorrect_submissions_gracefully() -> None:
    problem = get_problem("P10")
    task = problem.generate(0)

    for wrong in problem.incorrect_submissions(task):
        result = problem.check(wrong, task)
        assert not result.passed

    for bad in (None, "invalid", {}, {"gamma_psd": "yes"}):
        result = problem.check(bad, task)
        assert not result.passed
        assert result.score == 0.0
