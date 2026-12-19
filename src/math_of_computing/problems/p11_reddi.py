"""P11 prototype (draft): Adam failure and AMSGrad remedy on the Reddi sequence.

Kept unregistered with ``status="draft"`` until WP B registers ``adam``
(Week-2 integration per ``docs/PROJECT_SPEC.md`` and ``PROBLEMS.md``).
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from math_of_computing.core import (
    AdversarialCase,
    CheckResult,
    InvariantResult,
    ProblemMetadata,
)

_CONVENTIONS = frozenset(
    {
        "reddi-original",
        "reddi-theorem6-eps-inside",
        "bias-corrected-adam-vs-reddi-amsgrad",
    }
)
_RTOL = 1e-8
_ATOL = 1e-10


def _run_standalone_pair(task: Mapping[str, Any]) -> dict[str, Any]:
    """Independent scalar simulator for Adam and AMSGrad on the Reddi sequence.

    Does not import ``math_of_computing.optimizers.adam`` or ``amsgrad``.
    """
    c_value = float(task["c_value"])
    neg_slope = float(task["negative_slope"])
    period = int(task["period"])
    bound = float(task["bound"])
    horizon = int(task["horizon"])
    alpha = float(task["alpha"])
    beta1 = float(task["beta1"])
    beta2 = float(task["beta2"])
    eps = float(task["eps"])
    x1 = float(task["x1"])
    convention = str(task["algorithm_convention"])

    if convention not in _CONVENTIONS:
        raise ValueError(f"unsupported algorithm_convention: {convention!r}")

    eps_inside = convention == "reddi-theorem6-eps-inside"
    adam_bias_correct = convention == "bias-corrected-adam-vs-reddi-amsgrad"

    # Compute exact cumulative slope over the horizon [1..T]
    num_spikes = (horizon - 1) // period + 1
    num_regular = horizon - num_spikes
    total_slope = num_spikes * c_value - num_regular * neg_slope
    cycle_slope = c_value - (period - 1) * neg_slope

    if abs(cycle_slope) <= 1e-12:
        optimum_unique = False
        x_star: float | None = None
        counterexample_active = False
        optimal_cum_loss = 0.0
    elif cycle_slope > 0.0:
        optimum_unique = True
        x_star = -bound
        counterexample_active = True
        optimal_cum_loss = total_slope * (-bound)
    else:
        optimum_unique = True
        x_star = bound
        counterexample_active = False
        optimal_cum_loss = total_slope * bound

    # Adam state
    x_adam = x1
    m_adam = 0.0
    v_adam = 0.0
    adam_cum_loss = 0.0
    adam_min_x = x1

    # AMSGrad state (original Reddi Algorithm 2)
    x_ams = x1
    m_ams = 0.0
    v_ams = 0.0
    v_hat_ams = 0.0
    ams_cum_loss = 0.0

    for t in range(1, horizon + 1):
        slope = c_value if (t % period) == 1 else -neg_slope
        alpha_t = alpha / math.sqrt(t)

        # Record losses before update
        adam_cum_loss += slope * x_adam
        ams_cum_loss += slope * x_ams
        if x_adam < adam_min_x:
            adam_min_x = x_adam

        # Adam update
        m_adam = beta1 * m_adam + (1.0 - beta1) * slope
        v_adam = beta2 * v_adam + (1.0 - beta2) * (slope * slope)
        if adam_bias_correct:
            m_adam_eff = m_adam / (1.0 - beta1**t) if beta1 > 0.0 else m_adam
            v_adam_eff = v_adam / (1.0 - beta2**t) if beta2 > 0.0 else v_adam
        else:
            m_adam_eff = m_adam
            v_adam_eff = v_adam

        denom_adam = (
            math.sqrt(v_adam_eff + eps) if eps_inside else math.sqrt(v_adam_eff) + eps
        )
        x_adam = float(np.clip(x_adam - alpha_t * (m_adam_eff / denom_adam), -bound, bound))

        # AMSGrad update (Algorithm 2)
        m_ams = beta1 * m_ams + (1.0 - beta1) * slope
        v_ams = beta2 * v_ams + (1.0 - beta2) * (slope * slope)
        v_hat_ams = max(v_hat_ams, v_ams)
        denom_ams = (
            math.sqrt(v_hat_ams + eps) if eps_inside else math.sqrt(v_hat_ams) + eps
        )
        x_ams = float(np.clip(x_ams - alpha_t * (m_ams / denom_ams), -bound, bound))

    if x_adam < adam_min_x:
        adam_min_x = x_adam

    adam_regret = adam_cum_loss - optimal_cum_loss
    ams_regret = ams_cum_loss - optimal_cum_loss

    # Theorem 1 / Theorem 6 closed-form regret lower bound when period == 3, beta1 == 0
    theo_lower_bound: float | None = None
    if counterexample_active and period == 3 and beta1 == 0.0 and x1 == bound:
        # Each 3-step cycle incurs >= 2 * bound * (c_value - 2 * neg_slope)
        theo_lower_bound = (
            2.0 * bound * (c_value - 2.0 * neg_slope) * (horizon / 3.0)
        )

    return {
        "optimum_unique": optimum_unique,
        "x_star": x_star,
        "counterexample_active": counterexample_active,
        "adam_final_x": x_adam,
        "adam_min_x": adam_min_x,
        "adam_regret": adam_regret,
        "adam_avg_regret": adam_regret / horizon,
        "amsgrad_final_x": x_ams,
        "amsgrad_regret": ams_regret,
        "amsgrad_avg_regret": ams_regret / horizon,
        "_theo_lower_bound": theo_lower_bound,
    }


def _failed_result(
    started: float,
    message: str,
    invariant_names: tuple[str, ...],
) -> CheckResult:
    return CheckResult(
        passed=False,
        score=0.0,
        invariants={
            name: InvariantResult(passed=False, message=message)
            for name in invariant_names
        },
        runtime_seconds=time.perf_counter() - started,
        diagnostics={"error": message},
    )


def _finite_float(value: Any) -> tuple[bool, float]:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.floating, np.integer)
    ):
        return False, 0.0
    out = float(value)
    if not math.isfinite(out):
        return False, 0.0
    return True, out


class P11Reddi:
    """P11 anchor prototype: Adam non-convergence and AMSGrad remedy (Reddi et al.)."""

    metadata = ProblemMetadata(
        problem_id="P11",
        owner="C",
        kind="anchor",
        status="draft",
        title="Adam non-convergence and the AMSGrad remedy",
        dependency="WP B: Adam",
        optimizers=("adam", "amsgrad"),
        landscapes=("reddi-online",),
        source="Lecturer PDF; Reddi, Kale, and Kumar (2018), ICLR 2018, Thms. 1, 2, 6, Sec. 4-5",
        invariant_names=(
            "optimum-classification",
            "adam-drift",
            "amsgrad-remedy",
            "regret-separation",
        ),
        regular_instances=50,
    )

    def generate(self, seed: int) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        c_value = float(rng.uniform(3.0, 12.0))
        beta2 = 1.0 / (1.0 + c_value * c_value)
        max_alpha = math.sqrt(1.0 - beta2)
        alpha = float(rng.uniform(0.5 * max_alpha, 0.9 * max_alpha))
        cycles = int(rng.integers(300, 401))  # T in [900, 1200]
        return {
            "c_value": c_value,
            "negative_slope": 1.0,
            "period": 3,
            "bound": 1.0,
            "horizon": 3 * cycles,
            "alpha": alpha,
            "beta1": 0.0,
            "beta2": beta2,
            "eps": 0.0,
            "x1": 1.0,
            "algorithm_convention": "reddi-original",
        }

    def reference_solution(self, task: Mapping[str, Any]) -> dict[str, Any]:
        solved = _run_standalone_pair(task)
        return {
            "optimum_unique": solved["optimum_unique"],
            "x_star": solved["x_star"],
            "counterexample_active": solved["counterexample_active"],
            "adam_final_x": solved["adam_final_x"],
            "adam_min_x": solved["adam_min_x"],
            "adam_regret": solved["adam_regret"],
            "adam_avg_regret": solved["adam_avg_regret"],
            "amsgrad_final_x": solved["amsgrad_final_x"],
            "amsgrad_regret": solved["amsgrad_regret"],
            "amsgrad_avg_regret": solved["amsgrad_avg_regret"],
        }

    def adversarial_cases(self) -> Sequence[AdversarialCase]:
        c_t6 = 4.0
        beta2_t6 = 2.0 / ((1.0 + c_t6 * c_t6) * (c_t6 * c_t6))
        c_large = 100.0
        beta2_large = 1.0 / (1.0 + c_large * c_large)
        return (
            AdversarialCase(
                case_id="theorem6-eps-inside-fails-to-save-adam",
                category="reasoning-breaking",
                task={
                    "c_value": c_t6,
                    "negative_slope": 1.0,
                    "period": 3,
                    "bound": 1.0,
                    "horizon": 900,
                    "alpha": 0.7 * math.sqrt(1.0 - beta2_t6),
                    "beta1": 0.0,
                    "beta2": beta2_t6,
                    "eps": 1.0,
                    "x1": 1.0,
                    "algorithm_convention": "reddi-theorem6-eps-inside",
                },
                rationale=(
                    "Theorem 6 (Appendix F): adding eps = 1.0 inside sqrt(v_t + eps) "
                    "does not rescue Adam; x_{3k+1} still remains locked at +1."
                ),
            ),
            AdversarialCase(
                case_id="reversed-optimum-c-below-2",
                category="reasoning-breaking",
                task={
                    "c_value": 1.5,
                    "negative_slope": 1.0,
                    "period": 3,
                    "bound": 1.0,
                    "horizon": 300,
                    "alpha": 0.5,
                    "beta1": 0.0,
                    "beta2": 1.0 / (1.0 + 1.5 * 1.5),
                    "eps": 0.0,
                    "x1": 0.0,
                    "algorithm_convention": "reddi-original",
                },
                rationale=(
                    "C = 1.5 < 2 reverses the net cycle slope to -0.5, flipping the true "
                    "optimum to x_star = +1 (counterexample_active = False)."
                ),
            ),
            AdversarialCase(
                case_id="degenerate-zero-net-slope",
                category="degenerate",
                task={
                    "c_value": 2.0,
                    "negative_slope": 1.0,
                    "period": 3,
                    "bound": 1.0,
                    "horizon": 300,
                    "alpha": 0.5,
                    "beta1": 0.0,
                    "beta2": 1.0 / (1.0 + 4.0),
                    "eps": 0.0,
                    "x1": 0.5,
                    "algorithm_convention": "reddi-original",
                },
                rationale=(
                    "C = 2 makes the full-cycle objective identically 0, so no unique "
                    "optimum exists on [-1, 1]."
                ),
            ),
            AdversarialCase(
                case_id="ill-conditioned-large-c",
                category="ill-conditioned",
                task={
                    "c_value": c_large,
                    "negative_slope": 1.0,
                    "period": 3,
                    "bound": 1.0,
                    "horizon": 900,
                    "alpha": 0.7 * math.sqrt(1.0 - beta2_large),
                    "beta1": 0.0,
                    "beta2": beta2_large,
                    "eps": 0.0,
                    "x1": 1.0,
                    "algorithm_convention": "reddi-original",
                },
                rationale=(
                    "Extreme 100:1 gradient spike ratio with beta2 ~ 1e-4 tests float64 "
                    "stability of both Adam trapping and AMSGrad convergence."
                ),
            ),
            AdversarialCase(
                case_id="section5-realistic-momentum",
                category="other",
                task={
                    "c_value": 1010.0,
                    "negative_slope": 10.0,
                    "period": 101,
                    "bound": 1.0,
                    "horizon": 20200,
                    "alpha": 1.0,
                    "beta1": 0.9,
                    "beta2": 0.99,
                    "eps": 1e-8,
                    "x1": 0.0,
                    "algorithm_convention": "reddi-original",
                },
                rationale=(
                    "Section 5 synthetic counterexample with beta1 = 0.9, beta2 = 0.99 "
                    "shows Adam drifts to +1 while AMSGrad converges toward -1."
                ),
            ),
        )

    def incorrect_submissions(self, task: Mapping[str, Any]) -> Sequence[dict[str, Any]]:
        ref = self.reference_solution(task)
        # 1. Swapping Adam and AMSGrad outcomes (falsely claiming Adam converges)
        swapped = {
            **ref,
            "adam_final_x": ref["amsgrad_final_x"],
            "adam_min_x": ref["amsgrad_final_x"],
            "adam_regret": ref["amsgrad_regret"],
            "adam_avg_regret": ref["amsgrad_avg_regret"],
            "amsgrad_final_x": ref["adam_final_x"],
            "amsgrad_regret": ref["adam_regret"],
            "amsgrad_avg_regret": ref["adam_avg_regret"],
        }
        # 2. Wrong optimum classification
        wrong_opt = {
            **ref,
            "x_star": 1.0 if ref["x_star"] == -1.0 else -1.0,
            "counterexample_active": not ref["counterexample_active"],
        }
        # 3. Non-finite regret
        non_finite = {
            **ref,
            "adam_regret": float("inf"),
        }
        return (swapped, wrong_opt, non_finite)

    def check(self, submission: Any, task: Mapping[str, Any]) -> CheckResult:
        started = time.perf_counter()
        inv_names = self.metadata.invariant_names
        if not isinstance(submission, Mapping):
            return _failed_result(started, "submission must be a mapping", inv_names)

        ref = _run_standalone_pair(task)

        opt_unique = submission.get("optimum_unique")
        ce_active = submission.get("counterexample_active")
        if not isinstance(opt_unique, bool) or not isinstance(ce_active, bool):
            return _failed_result(
                started,
                "optimum_unique and counterexample_active must be booleans",
                inv_names,
            )

        x_star_raw = submission.get("x_star")
        if x_star_raw is None:
            x_star: float | None = None
        else:
            ok_xs, x_star_val = _finite_float(x_star_raw)
            if not ok_xs:
                return _failed_result(started, "x_star must be finite float or None", inv_names)
            x_star = x_star_val

        numeric_fields = (
            "adam_final_x",
            "adam_min_x",
            "adam_regret",
            "adam_avg_regret",
            "amsgrad_final_x",
            "amsgrad_regret",
            "amsgrad_avg_regret",
        )
        parsed: dict[str, float] = {}
        for key in numeric_fields:
            ok_val, val = _finite_float(submission.get(key))
            if not ok_val:
                return _failed_result(started, f"{key} must be a finite float", inv_names)
            parsed[key] = val

        # Invariant 1: optimum-classification
        if ref["x_star"] is None:
            x_star_ok = x_star is None
        else:
            x_star_ok = x_star is not None and math.isclose(
                x_star, ref["x_star"], rel_tol=_RTOL, abs_tol=_ATOL
            )
        opt_ok = bool(
            opt_unique == ref["optimum_unique"]
            and ce_active == ref["counterexample_active"]
            and x_star_ok
        )

        # Invariant 2: adam-drift
        adam_match = (
            math.isclose(parsed["adam_final_x"], ref["adam_final_x"], rel_tol=_RTOL, abs_tol=_ATOL)
            and math.isclose(parsed["adam_min_x"], ref["adam_min_x"], rel_tol=_RTOL, abs_tol=_ATOL)
            and math.isclose(parsed["adam_regret"], ref["adam_regret"], rel_tol=_RTOL, abs_tol=_ATOL)
            and math.isclose(parsed["adam_avg_regret"], ref["adam_avg_regret"], rel_tol=_RTOL, abs_tol=_ATOL)
        )
        if ref["counterexample_active"]:
            if ref["_theo_lower_bound"] is not None:
                adam_qual = (
                    parsed["adam_final_x"] >= float(task["bound"]) - 1e-9
                    and parsed["adam_min_x"] > 0.0
                    and parsed["adam_regret"] >= ref["_theo_lower_bound"] - 1e-8
                )
            else:
                adam_qual = parsed["adam_final_x"] > 0.9 * float(task["bound"])
        else:
            adam_qual = True
        adam_ok = bool(adam_match and adam_qual)

        # Invariant 3: amsgrad-remedy
        ams_match = (
            math.isclose(parsed["amsgrad_final_x"], ref["amsgrad_final_x"], rel_tol=_RTOL, abs_tol=_ATOL)
            and math.isclose(parsed["amsgrad_regret"], ref["amsgrad_regret"], rel_tol=_RTOL, abs_tol=_ATOL)
            and math.isclose(parsed["amsgrad_avg_regret"], ref["amsgrad_avg_regret"], rel_tol=_RTOL, abs_tol=_ATOL)
        )
        if ref["counterexample_active"]:
            if ref["_theo_lower_bound"] is not None:
                ams_qual = parsed["amsgrad_final_x"] < -0.9 * float(task["bound"])
            else:
                ams_qual = parsed["amsgrad_final_x"] < -0.5 * float(task["bound"])
        else:
            ams_qual = True
        ams_ok = bool(ams_match and ams_qual)

        # Invariant 4: regret-separation
        if ref["counterexample_active"]:
            sep_ok = bool(
                parsed["amsgrad_regret"] < parsed["adam_regret"]
                and (
                    ref["_theo_lower_bound"] is None
                    or parsed["amsgrad_avg_regret"] < 0.25 * parsed["adam_avg_regret"]
                )
            )
        else:
            sep_ok = bool(adam_match and ams_match)

        invariants = {
            "optimum-classification": InvariantResult(
                passed=opt_ok,
                expected={
                    "optimum_unique": ref["optimum_unique"],
                    "x_star": ref["x_star"],
                    "counterexample_active": ref["counterexample_active"],
                },
                actual={
                    "optimum_unique": opt_unique,
                    "x_star": x_star,
                    "counterexample_active": ce_active,
                },
                tolerance=_ATOL,
                message="Hindsight optimum classification must agree with sign of net cycle slope",
            ),
            "adam-drift": InvariantResult(
                passed=adam_ok,
                expected={
                    "adam_final_x": ref["adam_final_x"],
                    "adam_min_x": ref["adam_min_x"],
                    "adam_regret": ref["adam_regret"],
                    "theo_lower_bound": ref["_theo_lower_bound"],
                },
                actual={
                    "adam_final_x": parsed["adam_final_x"],
                    "adam_min_x": parsed["adam_min_x"],
                    "adam_regret": parsed["adam_regret"],
                },
                tolerance=_RTOL,
                message="Adam must drift to +1 and satisfy Theorem 1/6 linear regret bound on active cases",
            ),
            "amsgrad-remedy": InvariantResult(
                passed=ams_ok,
                expected={
                    "amsgrad_final_x": ref["amsgrad_final_x"],
                    "amsgrad_regret": ref["amsgrad_regret"],
                },
                actual={
                    "amsgrad_final_x": parsed["amsgrad_final_x"],
                    "amsgrad_regret": parsed["amsgrad_regret"],
                },
                tolerance=_RTOL,
                message="AMSGrad must converge toward x_star = -1 on active counterexample cases",
            ),
            "regret-separation": InvariantResult(
                passed=sep_ok,
                expected={
                    "adam_avg_regret": ref["adam_avg_regret"],
                    "amsgrad_avg_regret": ref["amsgrad_avg_regret"],
                },
                actual={
                    "adam_avg_regret": parsed["adam_avg_regret"],
                    "amsgrad_avg_regret": parsed["amsgrad_avg_regret"],
                },
                tolerance=_RTOL,
                message="AMSGrad must achieve strictly lower regret than Adam on active counterexamples",
            ),
        }
        passed_count = sum(item.passed for item in invariants.values())
        score = passed_count / len(invariants)
        passed = passed_count == len(invariants)
        return CheckResult(
            passed=passed,
            score=score,
            invariants=invariants,
            runtime_seconds=time.perf_counter() - started,
            diagnostics={
                "convention": str(task["algorithm_convention"]),
                "counterexample_active": ref["counterexample_active"],
            },
        )


# Intentionally unregistered while status == "draft" (awaits WP B's `adam` adapter).
