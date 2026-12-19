"""P13: Weighted vs. Euclidean projection in AMSGrad (Reddi et al. Lemma 4)."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.optimize import brentq

from math_of_computing.core import (
    AdversarialCase,
    CheckResult,
    FloatArray,
    InvariantResult,
    ProblemMetadata,
    validated_vector,
)
from math_of_computing.problems.registry import register_problem

_RTOL = 1e-10
_ATOL = 1e-12
_VI_TOL = 1e-11
_VIOLATION_EPS = 1e-12


def _euclidean_project(y: FloatArray, domain: str, radius: float) -> FloatArray:
    if domain == "box":
        return np.clip(y, -radius, radius).astype(np.float64)
    if domain == "l2_ball":
        norm_y = float(np.linalg.norm(y))
        if norm_y <= radius or norm_y == 0.0:
            return y.copy()
        return (y * (radius / norm_y)).astype(np.float64)
    raise ValueError(f"unsupported domain: {domain!r}")


def _weighted_l2_ball_project(
    y: FloatArray, q: FloatArray, radius: float
) -> tuple[FloatArray, float]:
    """Exact KKT secular-equation solver for argmin_{||x||_2 <= R} ||Q^{1/2}(x - y)||_2."""
    norm_y = float(np.linalg.norm(y))
    if norm_y <= radius:
        return y.copy(), 0.0

    r_sq = radius * radius

    def secular(nu: float) -> float:
        scaled = (q * y) / (q + nu)
        return float(np.dot(scaled, scaled) - r_sq)

    nu_hi = float(np.max(q)) * (norm_y / radius - 1.0)
    if nu_hi <= 0.0:
        nu_hi = 1.0
    while secular(nu_hi) > 0.0:
        nu_hi *= 2.0

    nu_star = float(brentq(secular, 0.0, nu_hi, xtol=1e-14, rtol=1e-14))
    u = ((q * y) / (q + nu_star)).astype(np.float64)
    return u, nu_star


def _q_norm(vec: FloatArray, q: FloatArray) -> float:
    return float(math.sqrt(float(np.dot(q, vec * vec))))


def _solve_independent(task: Mapping[str, Any]) -> dict[str, Any]:
    """Independent KKT secular-equation solver for P13."""
    domain = str(task["domain"])
    radius = float(task["radius"])
    q = validated_vector(task["q"], name="q")
    y = validated_vector(task["y"], name="y")
    x_star = validated_vector(task["x_star"], name="x_star")
    if not (q.shape == y.shape == x_star.shape):
        raise ValueError("q, y, and x_star must share the same 1D shape")

    u_euclidean = _euclidean_project(y, domain, radius)
    lemma4_applies = bool(np.all(q > 0.0))

    if not lemma4_applies:
        return {
            "lemma4_applies": False,
            "u_weighted": None,
            "u_euclidean": u_euclidean,
            "nu_star": None,
            "ratio_weighted": None,
            "ratio_euclidean": None,
            "euclidean_violates_lemma4": None,
        }

    if domain == "box":
        u_weighted = u_euclidean.copy()
        nu_star = 0.0
    elif domain == "l2_ball":
        u_weighted, nu_star = _weighted_l2_ball_project(y, q, radius)
    else:
        raise ValueError(f"unsupported domain: {domain!r}")

    denom = _q_norm(y - x_star, q)
    if denom == 0.0:
        ratio_weighted = 0.0
        ratio_euclidean = 0.0
    else:
        ratio_weighted = _q_norm(u_weighted - x_star, q) / denom
        ratio_euclidean = _q_norm(u_euclidean - x_star, q) / denom

    euclidean_violates = bool(ratio_euclidean > 1.0 + _VIOLATION_EPS)
    return {
        "lemma4_applies": True,
        "u_weighted": u_weighted,
        "u_euclidean": u_euclidean,
        "nu_star": nu_star,
        "ratio_weighted": ratio_weighted,
        "ratio_euclidean": ratio_euclidean,
        "euclidean_violates_lemma4": euclidean_violates,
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


def _optional_float(value: Any) -> tuple[bool, float | None]:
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


class P13WeightedProjection:
    """P13: Weighted vs. Euclidean projection in AMSGrad (Lemma 4)."""

    metadata = ProblemMetadata(
        problem_id="P13",
        owner="C",
        kind="extension",
        status="implemented",
        title="Weighted vs. Euclidean projection in AMSGrad (Lemma 4)",
        dependency="Independent",
        optimizers=("amsgrad",),
        landscapes=("weighted-projection-geometry",),
        source="Reddi, Kale, and Kumar (2018), ICLR 2018, Sec. 2, Sec. 4 Alg. 2, App. A p. 10, App. D p. 16, App. G Lemma 4",
        invariant_names=(
            "lemma4-weighted-contraction",
            "variational-inequality-and-feasibility",
            "box-projection-equivalence",
            "projection-accuracy",
        ),
        regular_instances=50,
    )

    def generate(self, seed: int) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        dim = int(rng.integers(2, 6))
        radius = float(rng.uniform(0.5, 3.0))

        # Construct anisotropic diagonal Q = diag(q) mimicking sqrt(v_hat_t)
        log_q = rng.uniform(-2.0, 3.0, size=(dim,))
        q = np.power(10.0, log_q).astype(np.float64)

        if seed % 2 == 0:
            # Construct instances that cleanly expose Euclidean Lemma 4 violation
            heavy_idx = int(np.argmax(q))
            light_idx = int(np.argmin(q))
            if heavy_idx == light_idx:
                light_idx = (heavy_idx + 1) % dim
            q[heavy_idx] = max(float(q[heavy_idx]), 100.0 * float(q[light_idx]))

            y = rng.normal(0.0, 0.1 * radius, size=(dim,)).astype(np.float64)
            y[heavy_idx] = radius * float(rng.uniform(0.15, 0.45))
            y[light_idx] = radius * float(rng.uniform(1.6, 3.2))

            x_star = np.zeros(dim, dtype=np.float64)
            x_star[heavy_idx] = radius * float(rng.uniform(0.85, 0.99))
        else:
            direction = rng.normal(0.0, 1.0, size=(dim,))
            direction = direction / float(np.linalg.norm(direction))
            y = (direction * radius * float(rng.uniform(1.2, 3.5))).astype(np.float64)

            x_dir = rng.normal(0.0, 1.0, size=(dim,))
            x_dir = x_dir / float(np.linalg.norm(x_dir))
            x_star = (x_dir * radius * float(rng.uniform(0.2, 0.95))).astype(np.float64)

        return {
            "domain": "l2_ball",
            "radius": radius,
            "q": q,
            "y": y,
            "x_star": x_star,
        }

    def reference_solution(self, task: Mapping[str, Any]) -> dict[str, Any]:
        return _solve_independent(task)

    def adversarial_cases(self) -> Sequence[AdversarialCase]:
        return (
            AdversarialCase(
                case_id="anisotropic-l2-ball-violation",
                category="ill-conditioned",
                task={
                    "domain": "l2_ball",
                    "radius": 1.0,
                    "q": np.array([1e6, 1.0], dtype=np.float64),
                    "y": np.array([0.2, 2.0], dtype=np.float64),
                    "x_star": np.array([1.0, 0.0], dtype=np.float64),
                },
                rationale=(
                    "kappa(Q) = 1e6 on the l2-ball causes naive Euclidean projection to violate "
                    "Lemma 4 strongly (ratio_euclidean > 1.1) while weighted projection contracts."
                ),
            ),
            AdversarialCase(
                case_id="box-domain-decoupling",
                category="other",
                task={
                    "domain": "box",
                    "radius": 1.0,
                    "q": np.array([1e6, 1.0], dtype=np.float64),
                    "y": np.array([0.2, 2.0], dtype=np.float64),
                    "x_star": np.array([1.0, 0.0], dtype=np.float64),
                },
                rationale=(
                    "On an axis-aligned box, diagonal Q decouples coordinatewise so weighted and "
                    "Euclidean projections coincide identically even at kappa(Q) = 1e6."
                ),
            ),
            AdversarialCase(
                case_id="interior-point-degenerate",
                category="degenerate",
                task={
                    "domain": "l2_ball",
                    "radius": 2.0,
                    "q": np.array([5.0, 0.1, 3.0], dtype=np.float64),
                    "y": np.array([0.5, -0.5, 0.5], dtype=np.float64),
                    "x_star": np.array([-0.5, 0.5, 0.0], dtype=np.float64),
                },
                rationale=(
                    "y lies strictly inside the l2-ball, so the constraint is inactive "
                    "(nu_star = 0, u_weighted = u_euclidean = y)."
                ),
            ),
            AdversarialCase(
                case_id="isotropic-metric-degenerate",
                category="degenerate",
                task={
                    "domain": "l2_ball",
                    "radius": 1.0,
                    "q": np.array([4.0, 4.0, 4.0], dtype=np.float64),
                    "y": np.array([2.0, -1.0, 2.0], dtype=np.float64),
                    "x_star": np.array([1.0, 0.0, 0.0], dtype=np.float64),
                },
                rationale=(
                    "Isotropic Q = c*I makes weighted and Euclidean projections coincide "
                    "identically with closed-form nu_star = c * (||y||_2 / R - 1)."
                ),
            ),
            AdversarialCase(
                case_id="non-pd-metric",
                category="reasoning-breaking",
                task={
                    "domain": "l2_ball",
                    "radius": 1.0,
                    "q": np.array([1.0, 0.0, 2.0], dtype=np.float64),
                    "y": np.array([1.0, 1.0, 1.0], dtype=np.float64),
                    "x_star": np.array([0.0, 0.0, 0.0], dtype=np.float64),
                },
                rationale=(
                    "Zero diagonal entry violates Q in S_+^d in Lemma 4; solver must classify "
                    "lemma4_applies = False rather than dividing by zero."
                ),
            ),
        )

    def incorrect_submissions(self, task: Mapping[str, Any]) -> Sequence[dict[str, Any]]:
        ref = self.reference_solution(task)
        # 1. Substituting naive Euclidean projection for weighted projection
        naive_euclidean = {
            **ref,
            "u_weighted": ref["u_euclidean"].copy(),
            "nu_star": 0.0,
            "ratio_weighted": ref["ratio_euclidean"],
            "euclidean_violates_lemma4": False,
        }
        # 2. Wrong lemma4_applies classification
        wrong_applies = {
            **ref,
            "lemma4_applies": not ref["lemma4_applies"],
        }
        # 3. Infeasible projection (unprojected y)
        unprojected = {
            **ref,
            "u_weighted": validated_vector(task["y"], name="y"),
        }
        return (naive_euclidean, wrong_applies, unprojected)

    def check(self, submission: Any, task: Mapping[str, Any]) -> CheckResult:
        started = time.perf_counter()
        inv_names = self.metadata.invariant_names
        if not isinstance(submission, Mapping):
            return _failed_result(started, "submission must be a mapping", inv_names)

        domain = str(task["domain"])
        radius = float(task["radius"])
        q = validated_vector(task["q"], name="q")
        y = validated_vector(task["y"], name="y")
        x_star = validated_vector(task["x_star"], name="x_star")
        dim = q.size
        ref = _solve_independent(task)

        lemma4_applies = submission.get("lemma4_applies")
        if not isinstance(lemma4_applies, bool):
            return _failed_result(started, "lemma4_applies must be a bool", inv_names)

        if "u_euclidean" not in submission:
            return _failed_result(started, "missing u_euclidean", inv_names)
        try:
            u_euclidean = validated_vector(submission["u_euclidean"], name="u_euclidean")
        except ValueError:
            return _failed_result(
                started, "u_euclidean must be a finite float64 vector", inv_names
            )
        if u_euclidean.shape != (dim,):
            return _failed_result(started, "u_euclidean has wrong shape", inv_names)

        u_weighted_raw = submission.get("u_weighted")
        u_weighted: FloatArray | None
        if u_weighted_raw is None:
            u_weighted = None
        else:
            try:
                u_weighted = validated_vector(u_weighted_raw, name="u_weighted")
            except ValueError:
                return _failed_result(
                    started, "u_weighted must be a finite float64 vector or None", inv_names
                )
            if u_weighted.shape != (dim,):
                return _failed_result(started, "u_weighted has wrong shape", inv_names)

        ok_nu, nu_star = _optional_float(submission.get("nu_star"))
        ok_rq, ratio_w = _optional_float(submission.get("ratio_weighted"))
        ok_re, ratio_e = _optional_float(submission.get("ratio_euclidean"))
        if not (ok_nu and ok_rq and ok_re):
            return _failed_result(
                started, "nu_star, ratio_weighted, ratio_euclidean must be finite floats or None", inv_names
            )

        violates = submission.get("euclidean_violates_lemma4")
        if violates is not None and not isinstance(violates, bool):
            return _failed_result(
                started, "euclidean_violates_lemma4 must be bool or None", inv_names
            )

        if ref["lemma4_applies"]:
            complete = (
                lemma4_applies is True
                and u_weighted is not None
                and nu_star is not None
                and ratio_w is not None
                and ratio_e is not None
                and violates is not None
            )
            if not complete:
                return _failed_result(
                    started,
                    "all weighted projection fields must be present when Q is positive definite",
                    inv_names,
                )

            assert u_weighted is not None
            assert nu_star is not None
            assert ratio_w is not None
            assert ratio_e is not None
            assert violates is not None

            # Invariant 1: Lemma 4 contraction r_Q <= 1
            contraction_ok = bool(
                ratio_w <= 1.0 + _VIOLATION_EPS
                and math.isclose(ratio_w, ref["ratio_weighted"], rel_tol=_RTOL, abs_tol=_ATOL)
                and math.isclose(ratio_e, ref["ratio_euclidean"], rel_tol=_RTOL, abs_tol=_ATOL)
                and violates == ref["euclidean_violates_lemma4"]
            )

            # Invariant 2: Feasibility + variational inequality <Q(y - u_Q), x_star - u_Q> <= 0
            if domain == "l2_ball":
                feasible = float(np.linalg.norm(u_weighted)) <= radius + _VI_TOL
            else:
                feasible = bool(np.all(np.abs(u_weighted) <= radius + _VI_TOL))
            q_diff = q * (y - u_weighted)
            vi_lhs = float(np.dot(q_diff, x_star - u_weighted))
            vi_scale = max(
                1.0,
                float(np.linalg.norm(q_diff)) * float(np.linalg.norm(x_star - u_weighted)),
            )
            vi_ok = bool(feasible and vi_lhs <= _VI_TOL * vi_scale and nu_star >= -_ATOL)

            # Invariant 3: Box equivalence
            if domain == "box":
                box_ok = bool(
                    float(np.max(np.abs(u_weighted - u_euclidean))) <= _ATOL
                    and violates is False
                )
            else:
                box_ok = True

            # Invariant 4: Exact accuracy against independent KKT reference
            acc_ok = bool(
                np.allclose(u_weighted, ref["u_weighted"], rtol=_RTOL, atol=_ATOL)
                and np.allclose(u_euclidean, ref["u_euclidean"], rtol=_RTOL, atol=_ATOL)
                and math.isclose(nu_star, ref["nu_star"], rel_tol=_RTOL, abs_tol=_ATOL)
            )
        else:
            all_none = (
                lemma4_applies is False
                and u_weighted is None
                and nu_star is None
                and ratio_w is None
                and ratio_e is None
                and violates is None
            )
            euc_ok = bool(np.allclose(u_euclidean, ref["u_euclidean"], rtol=_RTOL, atol=_ATOL))
            contraction_ok = all_none
            vi_ok = all_none
            box_ok = all_none
            acc_ok = bool(all_none and euc_ok)

        invariants = {
            "lemma4-weighted-contraction": InvariantResult(
                passed=contraction_ok,
                expected={
                    "ratio_weighted": ref["ratio_weighted"],
                    "ratio_euclidean": ref["ratio_euclidean"],
                    "euclidean_violates_lemma4": ref["euclidean_violates_lemma4"],
                },
                actual={
                    "ratio_weighted": ratio_w,
                    "ratio_euclidean": ratio_e,
                    "euclidean_violates_lemma4": violates,
                },
                tolerance=_RTOL,
                message="Weighted projection must satisfy Lemma 4 contraction r_Q <= 1 and classify Euclidean violation",
            ),
            "variational-inequality-and-feasibility": InvariantResult(
                passed=vi_ok,
                expected={"feasible": True, "vi_upper": 0.0} if ref["lemma4_applies"] else None,
                actual={"nu_star": nu_star},
                tolerance=_VI_TOL,
                message="u_weighted must be feasible and satisfy <Q(y - u_Q), x_star - u_Q> <= 0",
            ),
            "box-projection-equivalence": InvariantResult(
                passed=box_ok,
                expected=True,
                actual=box_ok,
                tolerance=_ATOL,
                message="On boxes, weighted and Euclidean projections must agree identically",
            ),
            "projection-accuracy": InvariantResult(
                passed=acc_ok,
                expected={
                    "u_weighted": ref["u_weighted"].tolist()
                    if ref["u_weighted"] is not None
                    else None,
                    "u_euclidean": ref["u_euclidean"].tolist(),
                    "nu_star": ref["nu_star"],
                },
                actual={
                    "u_weighted": u_weighted.tolist() if u_weighted is not None else None,
                    "u_euclidean": u_euclidean.tolist(),
                    "nu_star": nu_star,
                },
                tolerance=_RTOL,
                message="Weighted/Euclidean projections and multiplier nu_star must match KKT secular reference",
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
                "domain": domain,
                "lemma4_applies": ref["lemma4_applies"],
                "euclidean_violates_lemma4": ref["euclidean_violates_lemma4"],
            },
        )


register_problem(P13WeightedProjection())
