"""P19: stationary SGD covariance on a stochastic quadratic (Work package E).

Model. ``f(x) = 1/2 x^T H x`` with symmetric positive definite ``H``. A
minibatch gradient is ``g_t = H x_t + xi_t`` where ``xi_t`` is the mean of
``B`` independent zero-mean samples with covariance ``C``, so
``Cov[xi_t] = C / B``. SGD with constant step ``eta`` gives the linear
recursion ``x_(t+1) = A x_t - eta xi_t`` with ``A = I - eta H``. When
``rho(A) < 1`` the stationary covariance is the unique solution of the
discrete Lyapunov equation ``Sigma = A Sigma A^T + eta^2 C / B``.

Reference and checker are deliberately independent:

* ``reference_solution`` solves the Lyapunov equation with
  ``scipy.linalg.solve_discrete_lyapunov`` (Bartels-Stewart style solver).
* ``check`` rebuilds the answer in the eigenbasis of ``H``, where the
  equation decouples entrywise: ``S_ij = eta^2 Ct_ij / (B (1 - a_i a_j))``
  with ``a_i = 1 - eta lambda_i`` and ``Ct = Q^T C Q``.

Theorem limits are explicit classifications, not forced numbers:
``unstable_or_boundary`` when ``rho(A) >= 1`` (including a zero Hessian
eigenvalue) and ``covariance_undefined_heavy_tailed`` for Cauchy noise.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.linalg import solve_continuous_lyapunov, solve_discrete_lyapunov

from math_of_computing.core import AdversarialCase, CheckResult, InvariantResult, ProblemMetadata
from math_of_computing.problems.registry import register_problem

FINITE = "finite_stationary_covariance"
UNSTABLE = "unstable_or_boundary"
HEAVY_TAILED = "covariance_undefined_heavy_tailed"
CLASSIFICATIONS = (FINITE, UNSTABLE, HEAVY_TAILED)

SIGMA_RTOL = 1e-8          # Frobenius-relative distance to the eigenbasis closed form
RESIDUAL_RTOL = 1e-9       # ||Sigma - A Sigma A^T - Q||_F / (||Sigma||_F + ||Q||_F)
SYMMETRY_RTOL = 1e-10      # ||Sigma - Sigma^T||_F / ||Sigma||_F
PSD_RTOL = 1e-10           # lambda_min(Sigma) >= -PSD_RTOL * ||Sigma||_2
STABILITY_MARGIN = 1e-12   # rho(A) >= 1 - margin counts as the stability boundary

BATCH_SIZES = (2, 4, 8, 16, 32)


def _task(case, H, C, eta, batch_size, noise_model="gaussian", noise_scale=None, seed=None):
    H = np.asarray(H, dtype=np.float64)
    n = H.shape[0]
    return {
        "case": case,
        "seed": -1 if seed is None else int(seed),
        "H": H,
        "noise_cov": np.asarray(C, dtype=np.float64),
        "noise_scale": np.ones(n) if noise_scale is None else np.asarray(noise_scale, dtype=np.float64),
        "eta": float(eta),
        "batch_size": int(batch_size),
        "noise_model": noise_model,
    }


def _iteration_matrix(task) -> np.ndarray:
    H = task["H"]
    return np.eye(H.shape[0]) - task["eta"] * H


def _driving_term(task) -> np.ndarray:
    return task["eta"] ** 2 * task["noise_cov"] / task["batch_size"]


def _spectral_radius(task) -> float:
    return float(np.max(np.abs(1.0 - task["eta"] * np.linalg.eigvalsh(task["H"]))))


def _expected_classification(task) -> str:
    if task["noise_model"] == "cauchy":
        return HEAVY_TAILED
    if _spectral_radius(task) >= 1.0 - STABILITY_MARGIN:
        return UNSTABLE
    return FINITE


def _eigenbasis_covariance(task) -> np.ndarray:
    """Independent closed form: decouple the Lyapunov equation in H's eigenbasis."""
    lam, Q = np.linalg.eigh(task["H"])
    a = 1.0 - task["eta"] * lam
    Ct = Q.T @ task["noise_cov"] @ Q
    S = task["eta"] ** 2 * Ct / (task["batch_size"] * (1.0 - np.outer(a, a)))
    Sigma = Q @ S @ Q.T
    return 0.5 * (Sigma + Sigma.T)


def _as_matrix(value: Any, n: int) -> np.ndarray | None:
    if value is None or isinstance(value, (str, bool)):
        return None
    try:
        M = np.asarray(value)
    except (TypeError, ValueError, OverflowError):
        return None
    # Only real numbers count: text such as "0.5" and bools are malformed.
    if M.dtype.kind not in "iuf":
        return None
    M = M.astype(np.float64)
    if M.shape != (n, n) or not np.all(np.isfinite(M)):
        return None
    return M


def _relative(numerator: float, denominator: float) -> float:
    """numerator / denominator, with 0/0 = 0 (exact zero answer) and x/0 = inf for x > 0."""
    numerator, denominator = float(numerator), float(denominator)
    if denominator > 0.0:
        return numerator / denominator
    return 0.0 if numerator == 0.0 else float("inf")


def _summary(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    return "matrix" if isinstance(value, np.ndarray) else type(value).__name__


class P19SGDCovariance:
    metadata = ProblemMetadata(
        problem_id="P19",
        owner="E",
        kind="anchor",
        status="verified",
        title="Stationary SGD covariance via a discrete Lyapunov equation",
        dependency="WP A: Quadratic",
        optimizers=("sgd",),
        landscapes=("quadratic",),
        source="Lecturer PDF; Mandt, Hoffman & Blei (2017), JMLR 18, Sec. 3-4 (constant-rate SGD as a "
               "linear stochastic recursion); discrete Lyapunov equation as in scipy.linalg",
        invariant_names=("lyapunov-residual", "stationary-covariance", "stability-classification",
                         "symmetric-psd"),
    )

    # ------------------------------------------------------------------ generator (R5)
    def generate(self, seed: int) -> dict[str, Any]:
        """Seeded SPD Hessian, SPD minibatch noise covariance, stable step, batch size > 1.

        Every instance has one solution structure: ``rho(A) <= 0.98 < 1`` and
        Gaussian noise, so a unique finite stationary covariance exists.
        """
        rng = np.random.default_rng(1900 + int(seed))
        n = int(rng.integers(2, 5))
        Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
        lam = np.sort(rng.uniform(0.5, 5.0, size=n))
        H = Q @ np.diag(lam) @ Q.T
        H = 0.5 * (H + H.T)
        G = rng.normal(size=(n, n))
        C = G @ G.T / n + 0.1 * np.eye(n)
        eta = float(rng.uniform(0.1, 0.9)) * 2.0 / float(lam[-1])
        B = int(rng.choice(BATCH_SIZES))
        return _task("regular", H, 0.5 * (C + C.T), eta, B, seed=seed)

    # ------------------------------------------------------------------ reference (R1)
    def reference_solution(self, task) -> dict[str, Any]:
        classification = _expected_classification(task)
        if classification != FINITE:
            return {"classification": classification, "sigma": None}
        Sigma = solve_discrete_lyapunov(_iteration_matrix(task), _driving_term(task))
        return {"classification": FINITE, "sigma": 0.5 * (Sigma + Sigma.T)}

    # ------------------------------------------------------------------ adversarial (R4)
    def adversarial_cases(self):
        return (
            AdversarialCase(
                "pdf-cauchy-heavy-tailed", "reasoning-breaking",
                _task("pdf-cauchy-heavy-tailed", [[1.0]], [[1.0]], 0.5, 1,
                      noise_model="cauchy", noise_scale=[1.0]),
                "Required lecturer case: A=0.5 is stable but Cauchy noise has no variance, so C and "
                "Sigma are undefined; the Cauchy scale must not be used as a variance.",
            ),
            AdversarialCase(
                "stability-boundary-eta-2-over-L", "degenerate",
                _task("stability-boundary-eta-2-over-L", [[1.0]], [[1.0]], 2.0, 1),
                "A=-1, rho(A)=1: the scalar equation Sigma = Sigma + 4 has no solution.",
            ),
            AdversarialCase(
                "singular-hessian-random-walk", "degenerate",
                _task("singular-hessian-random-walk", np.diag([0.0, 1.0]), np.eye(2), 0.5, 1),
                "A zero eigenvalue gives a unit multiplier; the null-space coordinate is a random walk "
                "whose variance grows linearly, so no stationary covariance exists although eta < 2/L.",
            ),
            AdversarialCase(
                "near-boundary-ill-conditioned", "ill-conditioned",
                _task("near-boundary-ill-conditioned", np.diag([1e-3, 1.0]),
                      np.array([[1.0, 0.3], [0.3, 1.0]]), 1.999, 4),
                "kappa=1e3 and eta just below 2/L: multipliers 0.998 and -0.999 make 1-a_i a_j tiny or "
                "near 2, with a large slow-mode variance and an oscillating fast mode.",
            ),
        )

    # ------------------------------------------------------------------ wrong answers
    def incorrect_submissions(self, task):
        ref = self.reference_solution(task)
        if ref["classification"] != FINITE:
            return ({"classification": FINITE, "sigma": np.eye(task["H"].shape[0])},)
        A, H, C = _iteration_matrix(task), task["H"], task["noise_cov"]
        eta, B = task["eta"], task["batch_size"]
        return (
            {"classification": FINITE, "sigma": solve_discrete_lyapunov(A, eta ** 2 * C)},  # forgot 1/B
            {"classification": FINITE, "sigma": solve_discrete_lyapunov(A, eta * C / B)},   # eta, not eta^2
            # small-step continuous (Ornstein-Uhlenbeck) approximation H S + S H = eta C / B
            {"classification": FINITE, "sigma": solve_continuous_lyapunov(H, eta * C / B)},
            {"classification": UNSTABLE, "sigma": ref["sigma"]},                            # wrong label
            {"classification": FINITE, "sigma": "not a matrix"},                            # malformed
        )

    # ------------------------------------------------------------------ checker (R2, R3)
    def check(self, submission, task) -> CheckResult:
        started = time.perf_counter()
        sub = submission if isinstance(submission, dict) else {}
        n = task["H"].shape[0]
        expected = _expected_classification(task)
        label = sub.get("classification")
        raw_sigma = sub.get("sigma", "__missing__")
        rho = _spectral_radius(task)
        label_ok = isinstance(label, str) and label == expected

        checks: dict[str, InvariantResult] = {
            "stability-classification": InvariantResult(
                label_ok, expected=expected, actual=_summary(label),
                message=f"rho(I - eta H) = {rho:.12g}; finite covariance requires rho < 1 and finite noise variance",
            )
        }

        if expected != FINITE:
            no_number = raw_sigma is None
            why = ("Cauchy noise has no finite second moment, so C is undefined"
                   if expected == HEAVY_TAILED else "rho(A) >= 1, so the Lyapunov equation has no stationary solution")
            for name in ("lyapunov-residual", "stationary-covariance", "symmetric-psd"):
                checks[name] = InvariantResult(
                    no_number and label_ok, expected=None, actual=_summary(raw_sigma),
                    message=f"not applicable: {why}; a numeric Sigma must be rejected",
                )
        else:
            Sigma = _as_matrix(raw_sigma, n)
            A, Qd = _iteration_matrix(task), _driving_term(task)
            truth = _eigenbasis_covariance(task)
            if Sigma is None:
                for name in ("lyapunov-residual", "stationary-covariance", "symmetric-psd"):
                    checks[name] = InvariantResult(False, actual=_summary(raw_sigma),
                                                   message=f"sigma must be a finite {n}x{n} float matrix")
            else:
                # Zero noise (C = 0) makes Sigma = 0 the exact answer, so every relative measure
                # needs an explicit zero-denominator branch instead of dividing 0 by 0.
                residual = _relative(np.linalg.norm(Sigma - A @ Sigma @ A.T - Qd),
                                     np.linalg.norm(Sigma) + np.linalg.norm(Qd))
                distance = _relative(np.linalg.norm(Sigma - truth), np.linalg.norm(truth))
                norm = float(np.linalg.norm(Sigma))
                asym = _relative(np.linalg.norm(Sigma - Sigma.T), norm)
                min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (Sigma + Sigma.T))))
                psd_ok = asym <= SYMMETRY_RTOL and min_eig >= -PSD_RTOL * float(np.linalg.norm(Sigma, 2))
                checks["lyapunov-residual"] = InvariantResult(
                    residual <= RESIDUAL_RTOL, expected=0.0, actual=residual, tolerance=RESIDUAL_RTOL,
                    message="relative residual of Sigma = A Sigma A^T + eta^2 C / B")
                checks["stationary-covariance"] = InvariantResult(
                    distance <= SIGMA_RTOL, expected=0.0, actual=distance, tolerance=SIGMA_RTOL,
                    message="Frobenius-relative distance to the eigenbasis closed form eta^2 Ct_ij/(B(1-a_i a_j))")
                checks["symmetric-psd"] = InvariantResult(
                    bool(psd_ok), expected=">= 0", actual=min_eig, tolerance=PSD_RTOL,
                    message=f"covariance must be symmetric (rel. asymmetry {asym:.3g}) and positive semidefinite")

        score = sum(r.passed for r in checks.values()) / len(checks)
        return CheckResult(
            passed=all(r.passed for r in checks.values()),
            score=float(score),
            invariants=checks,
            case_id=task["case"] if task["case"] != "regular" else f"seed-{task['seed']}",
            runtime_seconds=time.perf_counter() - started,
            diagnostics={"spectral_radius": rho, "expected_classification": expected},
        )


register_problem(P19SGDCovariance())
