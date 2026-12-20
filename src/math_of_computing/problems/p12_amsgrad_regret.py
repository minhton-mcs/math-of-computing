"""P12: AMSGrad Theorem 4 regret bound and Lemma 2 preconditioned momentum bound."""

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

_RTOL = 1e-9
_ATOL = 1e-11
_INEQ_TOL = 1e-9


def _hindsight_box_minimizer(
    linear_terms: np.ndarray, quad_terms: np.ndarray, radius: float
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Closed-form box KKT minimizer of sum_t (<a_t, x> + 0.5 sum_i q_{t,i} x_i^2)."""
    total_a = np.sum(linear_terms, axis=0, dtype=np.float64)
    total_q = np.sum(quad_terms, axis=0, dtype=np.float64)
    x_star = np.zeros_like(total_a, dtype=np.float64)
    for idx in range(total_a.size):
        q_val = float(total_q[idx])
        a_val = float(total_a[idx])
        if q_val > 0.0:
            x_star[idx] = float(np.clip(-a_val / q_val, -radius, radius))
        elif a_val > 0.0:
            x_star[idx] = -radius
        elif a_val < 0.0:
            x_star[idx] = radius
        else:
            x_star[idx] = 0.0
    return x_star, total_a, total_q


def _solve_independent(task: Mapping[str, Any]) -> dict[str, Any]:
    """Independent Algorithm 2 recurrence and exact Theorem 4 / Lemma 2 formulas."""
    dim = int(task["dim"])
    horizon = int(task["horizon"])
    radius = float(task["radius"])
    alpha = float(task["alpha"])
    beta1 = float(task["beta1"])
    lam = float(task["lam"])
    beta2 = float(task["beta2"])
    eps = float(task["eps"])
    x = validated_vector(task["x1"], name="x1")
    linear_terms = np.asarray(task["linear_terms"], dtype=np.float64)
    quad_terms = np.asarray(task["quad_terms"], dtype=np.float64)

    if x.shape != (dim,):
        raise ValueError("x1 shape must equal (dim,)")
    if linear_terms.shape != (horizon, dim) or quad_terms.shape != (horizon, dim):
        raise ValueError("loss arrays must have shape (horizon, dim)")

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
    optimal_cum_loss = float(
        np.dot(total_a, x_star) + 0.5 * np.dot(total_q, x_star * x_star)
    )

    # Standalone Algorithm 2 simulation (independent of math_of_computing.optimizers.amsgrad)
    m = np.zeros(dim, dtype=np.float64)
    v = np.zeros(dim, dtype=np.float64)
    v_hat = np.zeros(dim, dtype=np.float64)
    grad_sq_sums = np.zeros(dim, dtype=np.float64)
    cum_loss = 0.0
    lemma2_lhs = 0.0
    middle_sum = 0.0

    for t in range(1, horizon + 1):
        a_t = linear_terms[t - 1]
        q_t = quad_terms[t - 1]
        cum_loss += float(np.dot(a_t, x) + 0.5 * np.dot(q_t, x * x))

        g_t = a_t + q_t * x
        grad_sq_sums += g_t * g_t

        alpha_t = alpha / math.sqrt(t)
        beta1_t = beta1 * (lam ** (t - 1))

        m = beta1_t * m + (1.0 - beta1_t) * g_t
        v = beta2 * v + (1.0 - beta2) * (g_t * g_t)
        v_hat = np.maximum(v_hat, v)
        sqrt_v_hat = np.sqrt(v_hat)

        if theorem_applies:
            lemma2_lhs += float(alpha_t * np.sum((m * m) / (sqrt_v_hat + eps)))
            middle_sum += float(beta1_t * np.sum(sqrt_v_hat) / alpha_t)

        x = np.clip(x - alpha_t * (m / (sqrt_v_hat + eps)), -radius, radius)

    regret = cum_loss - optimal_cum_loss

    if not theorem_applies:
        return {
            "theorem_applies": False,
            "gamma": gamma,
            "x_star": x_star,
            "regret": regret,
            "lemma2_lhs": None,
            "lemma2_bound": None,
            "theorem4_bound": None,
            "_total_a": total_a,
            "_total_q": total_q,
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
        * float(np.sum(np.sqrt(v_hat)))
    )
    term2 = (d_inf**2) / (2.0 * (1.0 - beta1)) * middle_sum
    term3 = lemma2_bound / (1.0 - beta1)
    theorem4_bound = term1 + term2 + term3

    return {
        "theorem_applies": True,
        "gamma": gamma,
        "x_star": x_star,
        "regret": regret,
        "lemma2_lhs": lemma2_lhs,
        "lemma2_bound": lemma2_bound,
        "theorem4_bound": theorem4_bound,
        "_total_a": total_a,
        "_total_q": total_q,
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


def _optional_finite_float(value: Any) -> tuple[bool, float | None]:
    if value is None:
        return True, None
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.floating, np.integer)
    ):
        return False, None
    out = float(value)
    if not math.isfinite(out):
        return False, None
    return True, out


class P12AmsgradRegret:
    """P12: Verify Reddi et al. (2018) Theorem 4 regret and Lemma 2 momentum bounds."""

    metadata = ProblemMetadata(
        problem_id="P12",
        owner="C",
        kind="extension",
        status="implemented",
        title="AMSGrad Theorem 4 regret bound and Lemma 2 momentum bound",
        dependency="Independent",
        optimizers=("amsgrad",),
        landscapes=("bounded-box-online-convex",),
        source="Reddi, Kale, and Kumar (2018), ICLR 2018, Sec. 4 Thm. 4 & Cor. 1, App. D Lemma 2",
        invariant_names=(
            "hindsight-kkt-optimality",
            "lemma2-inequality",
            "theorem4-regret-inequality",
            "reference-accuracy",
        ),
        regular_instances=50,
    )

    def generate(self, seed: int) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        dim = int(rng.integers(2, 5))
        horizon = int(rng.integers(40, 121))
        radius = float(rng.uniform(0.5, 2.0))
        alpha = float(rng.uniform(0.05, 0.3))
        beta2 = float(rng.uniform(0.5, 0.99))
        beta1 = float(rng.uniform(0.1, 0.85 * math.sqrt(beta2)))
        lam = float(rng.uniform(0.8, 0.98))
        eps = 0.0

        x1 = rng.uniform(-radius, radius, size=(dim,)).astype(np.float64)
        linear_terms = rng.normal(0.0, 1.5, size=(horizon, dim)).astype(np.float64)
        quad_terms = rng.uniform(0.0, 2.0, size=(horizon, dim)).astype(np.float64)

        # Ensure strictly nonzero first-step gradients so v_hat_1 > 0 even with eps = 0.0
        g1 = linear_terms[0] + quad_terms[0] * x1
        too_small = np.abs(g1) < 0.25
        if np.any(too_small):
            signs = np.where(g1 >= 0.0, 1.0, -1.0)
            linear_terms[0, too_small] += signs[too_small] * 0.5

        return {
            "dim": dim,
            "horizon": horizon,
            "radius": radius,
            "alpha": alpha,
            "beta1": beta1,
            "lam": lam,
            "beta2": beta2,
            "eps": eps,
            "x1": x1,
            "linear_terms": linear_terms,
            "quad_terms": quad_terms,
        }

    def reference_solution(self, task: Mapping[str, Any]) -> dict[str, Any]:
        solved = _solve_independent(task)
        return {
            "theorem_applies": solved["theorem_applies"],
            "gamma": solved["gamma"],
            "x_star": solved["x_star"],
            "regret": solved["regret"],
            "lemma2_lhs": solved["lemma2_lhs"],
            "lemma2_bound": solved["lemma2_bound"],
            "theorem4_bound": solved["theorem4_bound"],
        }

    def adversarial_cases(self) -> Sequence[AdversarialCase]:
        rng_sparse = np.random.default_rng(1202)
        t_sparse = 80
        d_sparse = 6
        sparse_a = np.zeros((t_sparse, d_sparse), dtype=np.float64)
        sparse_a[:, 0] = rng_sparse.normal(0.0, 1000.0, size=(t_sparse,))
        sparse_a[0, 0] = 1000.0
        for col in range(1, d_sparse):
            sparse_a[0, col] = 0.1 * (1.0 if col % 2 == 0 else -1.0)
            sparse_a[10::10, col] = rng_sparse.normal(0.0, 0.1, size=(t_sparse // 10 - 1,))
        sparse_q = np.zeros((t_sparse, d_sparse), dtype=np.float64)
        sparse_q[:, 0] = 0.5

        return (
            AdversarialCase(
                case_id="gamma-equals-one",
                category="reasoning-breaking",
                task={
                    "dim": 2,
                    "horizon": 30,
                    "radius": 1.0,
                    "alpha": 0.1,
                    "beta1": 0.9,
                    "lam": 0.95,
                    "beta2": 0.81,
                    "eps": 0.0,
                    "x1": np.array([0.2, -0.3], dtype=np.float64),
                    "linear_terms": np.tile(np.array([[1.0, -0.5]]), (30, 1)),
                    "quad_terms": np.full((30, 2), 0.5, dtype=np.float64),
                },
                rationale=(
                    "gamma = beta1 / sqrt(beta2) = 1.0 violates Theorem 4 / Lemma 2 hypothesis; "
                    "1/(1 - gamma) diverges so theorem_applies must be False."
                ),
            ),
            AdversarialCase(
                case_id="gamma-exceeds-one",
                category="reasoning-breaking",
                task={
                    "dim": 2,
                    "horizon": 30,
                    "radius": 1.0,
                    "alpha": 0.1,
                    "beta1": 0.95,
                    "lam": 0.95,
                    "beta2": 0.81,
                    "eps": 0.0,
                    "x1": np.array([0.2, -0.3], dtype=np.float64),
                    "linear_terms": np.tile(np.array([[1.0, -0.5]]), (30, 1)),
                    "quad_terms": np.full((30, 2), 0.5, dtype=np.float64),
                },
                rationale=(
                    "gamma > 1.0 makes the geometric-series denominator (1 - gamma) negative, "
                    "invalidating Theorem 4."
                ),
            ),
            AdversarialCase(
                case_id="sparse-anisotropic-scales",
                category="ill-conditioned",
                task={
                    "dim": d_sparse,
                    "horizon": t_sparse,
                    "radius": 1.0,
                    "alpha": 0.1,
                    "beta1": 0.5,
                    "lam": 0.9,
                    "beta2": 0.99,
                    "eps": 0.0,
                    "x1": np.zeros(d_sparse, dtype=np.float64),
                    "linear_terms": sparse_a,
                    "quad_terms": sparse_q,
                },
                rationale=(
                    "1e4 gradient scale disparity with 90% sparse coordinates verifies stability "
                    "and data-dependent bound advantage over worst-case d * G_inf * sqrt(T)."
                ),
            ),
            AdversarialCase(
                case_id="beta1-zero-linear-only",
                category="degenerate",
                task={
                    "dim": 2,
                    "horizon": 40,
                    "radius": 1.5,
                    "alpha": 0.2,
                    "beta1": 0.0,
                    "lam": 0.9,
                    "beta2": 0.9,
                    "eps": 0.0,
                    "x1": np.array([0.5, -0.5], dtype=np.float64),
                    "linear_terms": np.tile(np.array([[1.5, -2.0]]), (40, 1)),
                    "quad_terms": np.zeros((40, 2), dtype=np.float64),
                },
                rationale=(
                    "beta1 = 0 with pure linear losses collapses the momentum sum to zero and "
                    "places x_star strictly at a box vertex."
                ),
            ),
        )

    def incorrect_submissions(self, task: Mapping[str, Any]) -> Sequence[dict[str, Any]]:
        ref = self.reference_solution(task)
        # 1. Missing sqrt(1 + log T) factor in Lemma 2 bound
        missing_log = {
            **ref,
            "lemma2_bound": (
                ref["lemma2_bound"] / math.sqrt(1.0 + math.log(int(task["horizon"])))
                if ref["lemma2_bound"] is not None
                else 1.0
            ),
        }
        # 2. Unclipped / shifted x_star violating box KKT optimality
        bad_xstar = {
            **ref,
            "x_star": ref["x_star"] + float(task["radius"]) + 1.0,
        }
        # 3. Wrong theorem_applies flag
        wrong_flag = {
            **ref,
            "theorem_applies": not ref["theorem_applies"],
        }
        return (missing_log, bad_xstar, wrong_flag)

    def check(self, submission: Any, task: Mapping[str, Any]) -> CheckResult:
        started = time.perf_counter()
        inv_names = self.metadata.invariant_names
        if not isinstance(submission, Mapping):
            return _failed_result(started, "submission must be a mapping", inv_names)

        dim = int(task["dim"])
        radius = float(task["radius"])
        ref = _solve_independent(task)

        theorem_applies = submission.get("theorem_applies")
        if not isinstance(theorem_applies, bool):
            return _failed_result(started, "theorem_applies must be a bool", inv_names)

        ok_gamma, gamma = _optional_finite_float(submission.get("gamma"))
        ok_regret, regret = _optional_finite_float(submission.get("regret"))
        ok_l2_lhs, l2_lhs = _optional_finite_float(submission.get("lemma2_lhs"))
        ok_l2_bnd, l2_bnd = _optional_finite_float(submission.get("lemma2_bound"))
        ok_t4_bnd, t4_bnd = _optional_finite_float(submission.get("theorem4_bound"))
        if (
            not (ok_gamma and ok_regret and ok_l2_lhs and ok_l2_bnd and ok_t4_bnd)
            or gamma is None
            or regret is None
        ):
            return _failed_result(
                started, "numeric fields must be finite floats (or None when inapplicable)", inv_names
            )

        if "x_star" not in submission:
            return _failed_result(started, "missing x_star", inv_names)
        try:
            x_star = validated_vector(submission["x_star"], name="x_star")
        except ValueError:
            return _failed_result(started, "x_star must be a finite float64 vector", inv_names)
        if x_star.shape != (dim,):
            return _failed_result(started, "x_star has wrong shape", inv_names)

        # Invariant 1: hindsight box KKT optimality on submitted x_star
        grad_star = ref["_total_a"] + ref["_total_q"] * x_star
        in_box = bool(np.all(np.abs(x_star) <= radius + _ATOL))
        kkt_ok = in_box and all(
            (x_star[i] <= -radius + _ATOL and grad_star[i] >= -_INEQ_TOL)
            or (x_star[i] >= radius - _ATOL and grad_star[i] <= _INEQ_TOL)
            or (abs(x_star[i]) < radius - _ATOL and abs(grad_star[i]) <= _INEQ_TOL)
            for i in range(dim)
        )

        # Invariant 2 & 3: Lemma 2 and Theorem 4 inequalities (or explicit inapplicable classification)
        if ref["theorem_applies"]:
            bounds_present = (
                theorem_applies is True
                and l2_lhs is not None
                and l2_bnd is not None
                and t4_bnd is not None
            )
            lemma2_ok = bool(
                bounds_present
                and 0.0 <= l2_lhs <= l2_bnd + _INEQ_TOL
                and math.isclose(l2_lhs, ref["lemma2_lhs"], rel_tol=_RTOL, abs_tol=_ATOL)
                and math.isclose(l2_bnd, ref["lemma2_bound"], rel_tol=_RTOL, abs_tol=_ATOL)
            )
            theorem4_ok = bool(
                bounds_present
                and regret <= t4_bnd + _INEQ_TOL
                and math.isclose(t4_bnd, ref["theorem4_bound"], rel_tol=_RTOL, abs_tol=_ATOL)
            )
        else:
            all_none = (
                theorem_applies is False
                and l2_lhs is None
                and l2_bnd is None
                and t4_bnd is None
            )
            lemma2_ok = all_none
            theorem4_ok = all_none

        # Invariant 4: exact reference agreement on x_star, gamma, regret, theorem_applies
        ref_ok = bool(
            theorem_applies == ref["theorem_applies"]
            and math.isclose(gamma, ref["gamma"], rel_tol=_RTOL, abs_tol=_ATOL)
            and np.allclose(x_star, ref["x_star"], rtol=_RTOL, atol=_ATOL)
            and math.isclose(regret, ref["regret"], rel_tol=_RTOL, abs_tol=_ATOL)
        )

        invariants = {
            "hindsight-kkt-optimality": InvariantResult(
                passed=kkt_ok,
                expected=ref["x_star"].tolist(),
                actual=x_star.tolist(),
                tolerance=_INEQ_TOL,
                message="x_star must satisfy box KKT optimality on [-r, r]^d",
            ),
            "lemma2-inequality": InvariantResult(
                passed=lemma2_ok,
                expected={"lhs": ref["lemma2_lhs"], "bound": ref["lemma2_bound"]},
                actual={"lhs": l2_lhs, "bound": l2_bnd},
                tolerance=_RTOL,
                message="Lemma 2 momentum sum must satisfy S_mom <= B_L2 when gamma < 1 (or None when inapplicable)",
            ),
            "theorem4-regret-inequality": InvariantResult(
                passed=theorem4_ok,
                expected={"regret": ref["regret"], "bound": ref["theorem4_bound"]},
                actual={"regret": regret, "bound": t4_bnd},
                tolerance=_RTOL,
                message="Regret R_T must satisfy R_T <= B_T4 when gamma < 1 (or None when inapplicable)",
            ),
            "reference-accuracy": InvariantResult(
                passed=ref_ok,
                expected={
                    "theorem_applies": ref["theorem_applies"],
                    "gamma": ref["gamma"],
                    "regret": ref["regret"],
                },
                actual={
                    "theorem_applies": theorem_applies,
                    "gamma": gamma,
                    "regret": regret,
                },
                tolerance=_RTOL,
                message="Classification, gamma, x_star, and regret must match independent reference",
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
                "theorem_applies": ref["theorem_applies"],
                "regret_to_bound_ratio": (
                    float(ref["regret"] / ref["theorem4_bound"])
                    if ref["theorem_applies"] and ref["theorem4_bound"] > 0.0
                    else None
                ),
            },
        )


register_problem(P12AmsgradRegret())
