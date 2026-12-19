"""Prototype tests for P11 (unregistered draft awaiting WP B's `adam`)."""

from __future__ import annotations

import math

import numpy as np

from math_of_computing.environment import OptimizationEnvironment
from math_of_computing.landscapes.reddi_online import ReddiOnlineLandscape
from math_of_computing.optimizers.amsgrad import AMSGrad
from math_of_computing.problems import iter_problems
from math_of_computing.problems.p11_reddi import P11Reddi


def test_p11_remains_unregistered_draft_until_wp_b_adam_lands() -> None:
    registered_ids = {problem.metadata.problem_id for problem in iter_problems()}
    assert "P11" not in registered_ids
    assert P11Reddi.metadata.status == "draft"


def test_p11_prototype_passes_all_50_regular_and_adversarial_cases() -> None:
    problem = P11Reddi()
    tasks = [problem.generate(seed) for seed in range(problem.metadata.regular_instances)]
    assert len(tasks) == 50

    for seed, task in enumerate(tasks):
        ref = problem.reference_solution(task)
        result = problem.check(ref, task)
        assert result.passed, f"seed {seed} failed: {result}"
        assert result.runtime_seconds < 10.0
        assert ref["adam_final_x"] == 1.0
        assert ref["adam_min_x"] > 0.0
        assert ref["amsgrad_final_x"] < -0.95
        assert ref["amsgrad_regret"] < ref["adam_regret"]

    for case in problem.adversarial_cases():
        ref = problem.reference_solution(case.task)
        result = problem.check(ref, case.task)
        assert result.passed, f"adversarial {case.case_id} failed: {result}"

    for wrong in problem.incorrect_submissions(tasks[0]):
        assert not problem.check(wrong, tasks[0]).passed


def test_p11_amsgrad_side_matches_registered_adapter_and_environment() -> None:
    problem = P11Reddi()
    for seed in (0, 15, 42):
        task = problem.generate(seed)
        ref = problem.reference_solution(task)

        landscape = ReddiOnlineLandscape(
            c_value=task["c_value"],
            negative_slope=task["negative_slope"],
            period=task["period"],
            bound=task["bound"],
            mode="deterministic",
            init_value=task["x1"],
        )
        optimizer = AMSGrad(
            learning_rate=task["alpha"],
            beta1=task["beta1"],
            beta2=task["beta2"],
            eps=task["eps"],
            variant="reddi-original",
        )
        env = OptimizationEnvironment(
            optimizer,
            landscape,
            context_factory=landscape.make_context_factory(),
        )
        state = env.reset(seed=0)
        cum_loss = 0.0
        for t in range(1, task["horizon"] + 1):
            # Online regret evaluates f_t(x_t) BEFORE the step update
            cum_loss += landscape.loss(state.params, t)
            transition = env.step(
                action={"learning_rate": task["alpha"] / math.sqrt(t)}
            )
            state = transition.state

        opt_cum_loss = sum(
            landscape.loss(landscape.optimal_point, t)
            for t in range(1, task["horizon"] + 1)
        )
        env_regret = cum_loss - opt_cum_loss
        np.testing.assert_allclose(state.params[0], ref["amsgrad_final_x"], rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(env_regret, ref["amsgrad_regret"], rtol=1e-12, atol=1e-12)


def test_p11_bias_corrected_adam_also_drifts_to_plus_one() -> None:
    """Week-1 risk check: confirm Kingma & Ba bias-corrected Adam (WP B) also fails."""
    problem = P11Reddi()
    task_t1 = {
        **problem.generate(0),
        "algorithm_convention": "bias-corrected-adam-vs-reddi-amsgrad",
    }
    ref_t1 = problem.reference_solution(task_t1)
    assert problem.check(ref_t1, task_t1).passed
    assert ref_t1["adam_final_x"] == 1.0
    assert ref_t1["amsgrad_final_x"] < -0.95

    cases = {case.case_id: case for case in problem.adversarial_cases()}
    task_sec5 = {
        **cases["section5-realistic-momentum"].task,
        "algorithm_convention": "bias-corrected-adam-vs-reddi-amsgrad",
    }
    ref_sec5 = problem.reference_solution(task_sec5)
    assert problem.check(ref_sec5, task_sec5).passed
    assert ref_sec5["adam_final_x"] > 0.9
    assert ref_sec5["amsgrad_final_x"] < -0.5
