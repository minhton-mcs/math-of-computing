"""P10: AMSGrad effective learning-rate monotonicity and spike lock-in."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from math_of_computing.core import (
    AdversarialCase,
    CheckResult,
    FloatArray,
    InvariantResult,
    ProblemMetadata,
    validated_vector,
)
from math_of_computing.problems.registry import register_problem

_SCHEDULES = frozenset({"sqrt_decay", "constant", "increasing"})
_RTOL = 1e-10
_ATOL = 1e-12
_GAMMA_TOL = 1e-12


def _step_sizes(alpha: float, horizon: int, schedule: str) -> FloatArray:
    steps = np.arange(1, horizon + 1, dtype=np.float64)
    if schedule == "sqrt_decay":
        return alpha / np.sqrt(steps)
    if schedule == "constant":
        return np.full(horizon, alpha, dtype=np.float64)
    if schedule == "increasing":
        return alpha * np.sqrt(steps)
    raise ValueError(f"unsupported schedule: {schedule!r}")


def _solve_closed_form(task: Mapping[str, Any]) -> dict[str, Any]:
    """Independent closed-form solver for P10 (never imports AMSGrad)."""
    dim = int(task["dim"])
    horizon = int(task["horizon"])
    alpha = float(task["alpha"])
    beta1 = float(task["beta1"])
    beta2 = float(task["beta2"])
    eps = float(task["eps"])
    schedule = str(task["schedule"])
    x1 = validated_vector(task["x1"], name="x1")
    spike = validated_vector(task["spike"], name="spike")
    tail = validated_vector(task["tail"], name="tail")
    if x1.shape != (dim,) or spike.shape != (dim,) or tail.shape != (dim,):
        raise ValueError("task vector shapes must equal (dim,)")

    c_crit = np.sqrt(1.0 - beta2) * spike
    locked_mask = (spike > 0.0) & (np.abs(tail) <= c_crit)

    exponents = np.arange(horizon, dtype=np.float64)[:, None]  # 0 .. T-1
    if beta1 == 0.0:
        b1_pow = np.zeros((horizon, 1), dtype=np.float64)
        b1_pow[0, 0] = 1.0
    else:
        b1_pow = np.power(beta1, exponents)

    if beta2 == 0.0:
        b2_pow = np.zeros((horizon, 1), dtype=np.float64)
        b2_pow[0, 0] = 1.0
    else:
        b2_pow = np.power(beta2, exponents)

    # Geometric-series closed forms for m_t and v_t (t = 1..T)
    m_all = (1.0 - beta1) * b1_pow * spike[None, :] + (1.0 - b1_pow) * tail[None, :]
    v1 = (1.0 - beta2) * (spike**2)
    v_all = b2_pow * v1[None, :] + (1.0 - b2_pow) * (tail**2)[None, :]

    # Closed-form v_hat_t: locked permanently at v1 when |c_i| <= c_crit_i, else v_t
    is_monotone_dec = np.abs(tail) <= c_crit
    v_hat_all = np.where(is_monotone_dec[None, :], v1[None, :], v_all)

    alphas = _step_sizes(alpha, horizon, schedule)
    denom = np.sqrt(v_hat_all) + eps
    updates = alphas[:, None] * (m_all / denom)
    x_final = (x1 - np.sum(updates, axis=0)).astype(np.float64)

    inv_lr = np.sqrt(v_hat_all) / alphas[:, None]
    gamma_diff = inv_lr[1:, :] - inv_lr[:-1, :]
    min_per_step = np.min(gamma_diff, axis=1)
    min_gamma = float(np.min(min_per_step))
    violations = np.flatnonzero(min_per_step < -_GAMMA_TOL)
    gamma_psd = bool(violations.size == 0)
    first_violation_step = int(violations[0] + 1) if violations.size > 0 else None

    return {
        "gamma_psd": gamma_psd,
        "first_violation_step": first_violation_step,
        "c_crit": c_crit.astype(np.float64),
        "locked": [bool(flag) for flag in locked_mask],
        "v_hat_final": v_hat_all[-1, :].astype(np.float64),
        "x_final": x_final,
        "min_gamma": min_gamma,
        "_v1": v1.astype(np.float64),
        "_v_final": v_all[-1, :].astype(np.float64),
    }


def _failed_result(
    case_id: str,
    started: float,
    message: str,
    invariant_names: tuple[str, ...],
) -> CheckResult:
    invariants = {
        name: InvariantResult(passed=False, message=message) for name in invariant_names
    }
    return CheckResult(
        passed=False,
        score=0.0,
        invariants=invariants,
        case_id=case_id,
        runtime_seconds=time.perf_counter() - started,
        diagnostics={"error": message},
    )


def _extract_vector(
    mapping: Mapping[str, Any], key: str, expected_dim: int
) -> FloatArray | None:
    if key not in mapping:
        return None
    try:
        vec = validated_vector(mapping[key], name=key)
    except ValueError:
        return None
    if vec.shape != (expected_dim,):
        return None
    return vec


class P10AmsgradMonotonicity:
    """P10: Effective learning-rate monotonicity (Gamma_{t+1} >= 0) & spike lock-in."""

    metadata = ProblemMetadata(
        problem_id="P10",
        owner="C",
        kind="extension",
        status="implemented",
        title="AMSGrad effective learning-rate monotonicity and spike lock-in",
        dependency="Independent",
        optimizers=("amsgrad",),
        landscapes=("spike-tail-gradient-sequence",),
        source="Reddi, Kale, and Kumar (2018), ICLR 2018, Sec. 3 Eq. (2), Sec. 4 Alg. 2, App. D",
        invariant_names=(
            "vhat-monotone",
            "gamma-psd-classification",
            "lock-in-consistency",
            "trajectory-accuracy",
        ),
        regular_instances=50,
    )

    def generate(self, seed: int) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        dim = int(rng.integers(2, 6))
        horizon = int(rng.integers(20, 81))
        alpha = float(rng.uniform(0.01, 0.2))
        beta1 = float(rng.uniform(0.0, 0.9))
        beta2 = float(rng.uniform(0.5, 0.99))
        eps = 1e-8
        x1 = rng.uniform(-1.0, 1.0, size=(dim,)).astype(np.float64)
        spike = rng.uniform(5.0, 50.0, size=(dim,)).astype(np.float64)

        c_crit = np.sqrt(1.0 - beta2) * spike
        tail = np.empty(dim, dtype=np.float64)
        # Ensure at least one locked coordinate (index 0) and one unlocked coordinate (index 1)
        signs = rng.choice([-1.0, 1.0], size=(dim,))
        tail[0] = signs[0] * rng.uniform(0.1, 0.8) * c_crit[0]
        tail[1] = signs[1] * rng.uniform(1.2, 2.5) * c_crit[1]
        for idx in range(2, dim):
            factor = float(rng.uniform(0.15, 2.2))
            if abs(factor - 1.0) < 0.05:
                factor = 0.75
            tail[idx] = signs[idx] * factor * c_crit[idx]

        return {
            "dim": dim,
            "horizon": horizon,
            "alpha": alpha,
            "beta1": beta1,
            "beta2": beta2,
            "eps": eps,
            "schedule": "sqrt_decay",
            "x1": x1,
            "spike": spike,
            "tail": tail,
        }

    def reference_solution(self, task: Mapping[str, Any]) -> dict[str, Any]:
        solved = _solve_closed_form(task)
        return {
            "gamma_psd": solved["gamma_psd"],
            "first_violation_step": solved["first_violation_step"],
            "c_crit": solved["c_crit"],
            "locked": solved["locked"],
            "v_hat_final": solved["v_hat_final"],
            "x_final": solved["x_final"],
            "min_gamma": solved["min_gamma"],
        }

    def adversarial_cases(self) -> Sequence[AdversarialCase]:
        return (
            AdversarialCase(
                case_id="increasing-step-size",
                category="reasoning-breaking",
                task={
                    "dim": 2,
                    "horizon": 25,
                    "alpha": 0.1,
                    "beta1": 0.5,
                    "beta2": 0.9,
                    "eps": 1e-8,
                    "schedule": "increasing",
                    "x1": np.array([0.5, -0.5], dtype=np.float64),
                    "spike": np.array([10.0, 6.0], dtype=np.float64),
                    "tail": np.array([0.5, -0.2], dtype=np.float64),
                },
                rationale=(
                    "Increasing step size alpha_t = alpha * sqrt(t) violates Gamma_{t+1} >= 0 "
                    "even though v_hat_t is non-decreasing."
                ),
            ),
            AdversarialCase(
                case_id="zero-gradients-with-eps",
                category="degenerate",
                task={
                    "dim": 2,
                    "horizon": 20,
                    "alpha": 0.1,
                    "beta1": 0.9,
                    "beta2": 0.99,
                    "eps": 1e-8,
                    "schedule": "sqrt_decay",
                    "x1": np.array([0.25, -0.75], dtype=np.float64),
                    "spike": np.array([0.0, 0.0], dtype=np.float64),
                    "tail": np.array([0.0, 0.0], dtype=np.float64),
                },
                rationale=(
                    "All-zero gradients must yield finite zero updates and Gamma_{t+1} = 0 "
                    "without 0/0 NaNs."
                ),
            ),
            AdversarialCase(
                case_id="extreme-spike-beta2-near-1",
                category="ill-conditioned",
                task={
                    "dim": 2,
                    "horizon": 50,
                    "alpha": 0.05,
                    "beta1": 0.9,
                    "beta2": 0.9999,
                    "eps": 1e-8,
                    "schedule": "sqrt_decay",
                    "x1": np.array([1.0, -1.0], dtype=np.float64),
                    "spike": np.array([1e4, 1e4], dtype=np.float64),
                    "tail": np.array([99.0, 101.0], dtype=np.float64),
                },
                rationale=(
                    "Straddles exact critical lock-in threshold c_crit = 100.0 with beta2 = 0.9999 "
                    "and spike magnitude 1e4."
                ),
            ),
        )

    def incorrect_submissions(self, task: Mapping[str, Any]) -> Sequence[dict[str, Any]]:
        ref = _solve_closed_form(task)
        # 1. Adam-style un-maximized v_T instead of AMSGrad v_hat_T
        adam_like = {
            "gamma_psd": ref["gamma_psd"],
            "first_violation_step": ref["first_violation_step"],
            "c_crit": ref["c_crit"].copy(),
            "locked": [False for _ in ref["locked"]],
            "v_hat_final": ref["_v_final"].copy(),
            "x_final": ref["x_final"] + 0.05,
            "min_gamma": ref["min_gamma"],
        }
        # 2. Wrong Gamma_psd classification
        wrong_gamma = {
            **self.reference_solution(task),
            "gamma_psd": not ref["gamma_psd"],
            "first_violation_step": 1 if ref["gamma_psd"] else None,
        }
        # 3. Non-finite corruption
        corrupted = {
            **self.reference_solution(task),
            "x_final": np.full(int(task["dim"]), np.nan, dtype=np.float64),
        }
        return (adam_like, wrong_gamma, corrupted)

    def check(self, submission: Any, task: Mapping[str, Any]) -> CheckResult:
        started = time.perf_counter()
        inv_names = self.metadata.invariant_names
        if not isinstance(submission, Mapping):
            return _failed_result("", started, "submission must be a mapping", inv_names)

        dim = int(task["dim"])
        ref = _solve_closed_form(task)

        c_crit = _extract_vector(submission, "c_crit", dim)
        v_hat_final = _extract_vector(submission, "v_hat_final", dim)
        x_final = _extract_vector(submission, "x_final", dim)
        if c_crit is None or v_hat_final is None or x_final is None:
            return _failed_result(
                "",
                started,
                "submission arrays c_crit, v_hat_final, x_final must be finite float64 vectors of shape (dim,)",
                inv_names,
            )

        gamma_psd = submission.get("gamma_psd")
        if not isinstance(gamma_psd, bool):
            return _failed_result("", started, "gamma_psd must be a bool", inv_names)

        first_violation = submission.get("first_violation_step")
        if first_violation is not None and (
            isinstance(first_violation, bool) or not isinstance(first_violation, int)
        ):
            return _failed_result(
                "", started, "first_violation_step must be int or None", inv_names
            )

        locked = submission.get("locked")
        if (
            not isinstance(locked, (list, tuple))
            or len(locked) != dim
            or not all(isinstance(item, bool) for item in locked)
        ):
            return _failed_result(
                "", started, "locked must be a sequence of dim booleans", inv_names
            )

        min_gamma_raw = submission.get("min_gamma")
        if isinstance(min_gamma_raw, bool) or not isinstance(
            min_gamma_raw, (int, float, np.floating, np.integer)
        ):
            return _failed_result("", started, "min_gamma must be a finite float", inv_names)
        min_gamma = float(min_gamma_raw)
        if not math.isfinite(min_gamma):
            return _failed_result("", started, "min_gamma must be finite", inv_names)

        # Invariant 1: vhat-monotone (v_hat_final >= max(v_1, v_T) and matches reference)
        lower_envelope = np.maximum(ref["_v1"], ref["_v_final"])
        envelope_tol = _RTOL * np.maximum(1.0, lower_envelope) + _ATOL
        vhat_monotone_ok = bool(
            np.all(v_hat_final >= lower_envelope - envelope_tol)
            and np.allclose(v_hat_final, ref["v_hat_final"], rtol=_RTOL, atol=_ATOL)
        )

        # Invariant 2: gamma-psd-classification
        gamma_ok = bool(
            gamma_psd == ref["gamma_psd"]
            and first_violation == ref["first_violation_step"]
            and math.isclose(min_gamma, ref["min_gamma"], rel_tol=_RTOL, abs_tol=_ATOL)
        )

        # Invariant 3: lock-in-consistency
        c_crit_ok = bool(np.allclose(c_crit, ref["c_crit"], rtol=_RTOL, atol=_ATOL))
        locked_match = list(locked) == ref["locked"]
        locked_vhat_ok = all(
            math.isclose(
                float(v_hat_final[idx]),
                float(ref["_v1"][idx]),
                rel_tol=_RTOL,
                abs_tol=_ATOL,
            )
            for idx, is_locked in enumerate(locked)
            if is_locked
        )
        lock_in_ok = bool(c_crit_ok and locked_match and locked_vhat_ok)

        # Invariant 4: trajectory-accuracy
        traj_ok = bool(np.allclose(x_final, ref["x_final"], rtol=_RTOL, atol=_ATOL))

        invariants = {
            "vhat-monotone": InvariantResult(
                passed=vhat_monotone_ok,
                expected=ref["v_hat_final"].tolist(),
                actual=v_hat_final.tolist(),
                tolerance=_RTOL,
                message="v_hat_T must dominate max(v_1, v_T) and match closed-form AMSGrad",
            ),
            "gamma-psd-classification": InvariantResult(
                passed=gamma_ok,
                expected={
                    "gamma_psd": ref["gamma_psd"],
                    "first_violation_step": ref["first_violation_step"],
                    "min_gamma": ref["min_gamma"],
                },
                actual={
                    "gamma_psd": gamma_psd,
                    "first_violation_step": first_violation,
                    "min_gamma": min_gamma,
                },
                tolerance=_ATOL,
                message="Gamma_{t+1} PSD classification and first violation step must match",
            ),
            "lock-in-consistency": InvariantResult(
                passed=lock_in_ok,
                expected={"c_crit": ref["c_crit"].tolist(), "locked": ref["locked"]},
                actual={"c_crit": c_crit.tolist(), "locked": list(locked)},
                tolerance=_RTOL,
                message="Critical threshold sqrt(1 - beta2)*S and locked coordinates must agree",
            ),
            "trajectory-accuracy": InvariantResult(
                passed=traj_ok,
                expected=ref["x_final"].tolist(),
                actual=x_final.tolist(),
                tolerance=_RTOL,
                message="Final iterate x_{T+1} must match closed-form Algorithm 2 trajectory",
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
                "schedule": str(task["schedule"]),
                "max_x_error": float(np.max(np.abs(x_final - ref["x_final"]))),
            },
        )


register_problem(P10AmsgradMonotonicity())
