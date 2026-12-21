"""P11 checker and optimizer integration tests."""

from __future__ import annotations

import math

import numpy as np

from math_of_computing.environment import OptimizationEnvironment
from math_of_computing.experiments import get_experiment
from math_of_computing.landscapes.reddi_online import ReddiOnlineLandscape
from math_of_computing.optimizers.amsgrad import AMSGrad
from math_of_computing.problems import get_problem, iter_problems
from math_of_computing.problems.p11_reddi import P11Reddi


def test_p11_is_registered_as_verified() -> None:
    registered_ids = {problem.metadata.problem_id for problem in iter_problems()}
    assert "P11" in registered_ids
    problem = get_problem("P11")
    assert isinstance(problem, P11Reddi)
    assert problem.metadata.status == "verified"


def test_p11_rejects_malformed_and_non_finite_submissions() -> None:
    problem = get_problem("P11")
    task = problem.generate(0)
    ref = problem.reference_solution(task)

    malformed_cases = (
        None,
        "not-a-mapping",
        {},
        {**ref, "optimum_unique": "yes"},
        {**ref, "x_star": float("nan")},
        {**ref, "x_star": 10**1000},
        {**ref, "amsgrad_regret": float("inf")},
        {**ref, "adam_final_x": "1.0"},
    )
    for bad in malformed_cases:
        result = problem.check(bad, task)
        assert not result.passed
        assert result.score == 0.0
        assert set(problem.metadata.invariant_names) <= set(result.invariants)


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
    experiment = get_experiment("P11")
    for seed in (0, 15, 42):
        result = experiment.run(seed)
        metrics = result.metrics
        horizon = result.configuration["horizon"]

        assert result.seed == seed
        assert result.configuration["gradient_evaluations_per_optimizer"] == horizon
        assert metrics["checker"]["passed"]
        assert metrics["adam_final_x"] == 1.0
        assert metrics["adam_min_x"] > 0.0
        assert metrics["amsgrad_final_x"] < -0.95
        assert metrics["amsgrad_regret"] < metrics["adam_regret"]

        for name, trace in metrics["traces"].items():
            assert len(trace["iterates"]) == horizon + 1
            assert len(trace["online_losses"]) == horizon
            assert len(trace["cumulative_regret"]) == horizon
            assert trace["iterates"][-1] == metrics[f"{name}_final_x"]
            assert trace["cumulative_regret"][-1] == metrics[f"{name}_regret"]


def test_p11_bias_corrected_adam_with_nonzero_first_moment_memory(monkeypatch):
    # All regular seeds use beta1=0, which makes the first-moment correction trivial.
    task = next(
        case.task for case in P11Reddi().adversarial_cases()
        if case.case_id == "section5-realistic-momentum"
    )
    monkeypatch.setattr(P11Reddi, "generate", lambda self, seed: task)
    result = get_experiment("P11").run(seed=0)
    assert result.configuration["algorithm_convention"] == "bias-corrected-adam-vs-reddi-amsgrad"
    assert result.configuration["beta1"] == 0.9
    assert result.metrics["checker"]["passed"], result.metrics["checker"]
    assert result.metrics["adam_final_x"] > 0.9
    assert result.metrics["amsgrad_regret"] < result.metrics["adam_regret"]
