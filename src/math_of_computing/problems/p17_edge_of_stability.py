"""P17 anchor: MLP sharpness at the edge of stability (Work package D).

Statement and worked solution: ``docs/problems/P17.md``.

Part (a), GD. Full-batch GD ``theta <- theta - eta grad L(theta)`` trains the
bias-free tanh MLP of ``landscapes/mlp.py``. At checkpoints
``k = 0, c, 2c, ..., steps`` a submission reports the loss, the largest
*algebraic* Hessian eigenvalue ``lambda_k`` with a unit eigenvector and its
residual, the normalized sharpness ``r_k = eta lambda_k / 2`` and one
classification:

* ``edge_of_stability_not_applicable`` when the start is a stationary point
  (``||grad L(theta_0)|| <= 1e-12``): the optimizer never moves, so there are
  no training dynamics in which sharpness could rise.
* ``observed`` when ``r_0 < 0.9``, the median of the last five ratios lies in
  ``[0.9, 1.1]`` and the mean of the last five losses is below the initial loss.
* ``not_observed`` otherwise.

Part (b), RMSProp. The same network and start trained by RMSProp,
``v_{k+1} = rho v_k + (1 - rho) g_k^2``,
``theta_{k+1} = theta_k - eta g_k / (sqrt(v_{k+1}) + epsilon)``, ``v_0 = 0``.
The step taken from ``theta_k`` is preconditioned by
``P_k = diag(sqrt(v_{k+1}) + epsilon)``, so its local linearization is governed
by ``P_k^{-1} H_k``. The submission reports the same quantities for the
symmetric similar matrix ``D_k H_k D_k`` (``D_k = P_k^{-1/2}``), ratios
``eta_rms lambda_k / 2`` and a classification by the same rule with the
``< 0.9`` condition moved from checkpoint 0 to the first checkpoint at or after
the averaging time ``1/(1 - rho)`` (``rmsprop_rise_index``). Without bias
correction ``v_1 = (1 - rho) g_0^2`` underestimates the squared gradient by
``1/(1 - rho)``, so ``r_0`` is inflated by ``sqrt(1/(1 - rho))`` and says
nothing about sharpening.

Independence: the reference submission estimates eigenpairs by shifted HVP
power iteration (``_sharpness.top_eigenpair``) and runs the registered
``RMSProp`` optimizer; the checker never calls that estimator, the HVP or the
optimizer class. It replays both updates itself and compares against
``numpy.linalg.eigh`` of dense matrices assembled from explicit second
derivatives.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import time
from typing import Any, Sequence

import numpy as np

from math_of_computing.core import (
    AdversarialCase,
    CheckResult,
    FloatArray,
    InvariantResult,
    ProblemMetadata,
    StepContext,
)
from math_of_computing.landscapes.mlp import MlpLandscape
from math_of_computing.optimizers.rmsprop import RMSProp
from math_of_computing.problems import _sharpness as sharpness
from math_of_computing.problems.registry import register_problem

NOT_APPLICABLE = "edge_of_stability_not_applicable"
OBSERVED = "observed"
NOT_OBSERVED = "not_observed"
LABELS = (OBSERVED, NOT_OBSERVED, NOT_APPLICABLE)

# Regular-instance configuration (ANCHOR_PROBLEMS.md, P17).
REGULAR_LEARNING_RATE = 1.0
REGULAR_STEPS = 1000
REGULAR_CHECKPOINT_EVERY = 50
REGULAR_WIDTH = 4
INIT_SCALE = 0.1
REGULAR_RMSPROP_LEARNING_RATE = 0.01
RMSPROP_RHO = 0.9
RMSPROP_EPSILON = 1e-8
_RMSPROP_REGULAR = dict(
    rmsprop_learning_rate=REGULAR_RMSPROP_LEARNING_RATE,
    rmsprop_rho=RMSPROP_RHO,
    rmsprop_epsilon=RMSPROP_EPSILON,
)

# Decision rule.
INITIAL_RATIO_BELOW = 0.9
BAND = (0.9, 1.1)
TAIL = 5
STATIONARY_GRADIENT_NORM = 1e-12
LABEL_TIE_MARGIN = 1e-6

# Tolerances.
EIGENVALUE_RTOL = 1e-5  # vs dense eigh, relative to max(1, |lambda_ref|)
RESIDUAL_TOL = sharpness.DEFAULT_TOLERANCE  # ||H q - lambda q|| <= tol max(1, |lambda|)
RESIDUAL_REPORT_TOL = 1e-9  # submitted residual vs recomputed, relative to max(1, |lambda|)
UNIT_NORM_TOL = 1e-8
VALUE_ATOL, VALUE_RTOL = 1e-10, 1e-8  # losses and probe loss changes

SUBMISSION_ARRAYS = ("losses", "sharpness", "eigenvectors", "residuals", "ratios", "probe_loss_changes")
RMSPROP_ARRAYS = ("losses", "sharpness", "eigenvectors", "residuals", "ratios")


@dataclass(frozen=True)
class EdgeOfStabilityTask:
    """One GD run and one RMSProp run from ``initial_params``.

    ``probe_params`` (shape ``(k, P)``) asks for ``L(probe) - L(theta_0)``.
    Both runs share ``steps`` and ``checkpoint_every``.
    """

    case: str
    seed: int
    learning_rate: float
    steps: int
    checkpoint_every: int
    inputs: FloatArray
    targets: FloatArray
    hidden_width: int
    initial_params: FloatArray
    probe_params: FloatArray
    rmsprop_learning_rate: float
    rmsprop_rho: float
    rmsprop_epsilon: float

    @property
    def checkpoints(self) -> tuple[int, ...]:
        return tuple(range(0, self.steps + 1, self.checkpoint_every))


def _landscape(task: EdgeOfStabilityTask) -> MlpLandscape:
    return MlpLandscape(task.inputs, task.targets, task.hidden_width)


def _gd_checkpoint_params(task: EdgeOfStabilityTask) -> list[FloatArray]:
    """Full-batch GD iterates at every checkpoint, ``theta - eta * grad``."""
    landscape = _landscape(task)
    params = task.initial_params.copy()
    wanted = set(task.checkpoints)
    snapshots = []
    for step in range(task.steps + 1):
        if step in wanted:
            snapshots.append(params.copy())
        if step < task.steps:
            params = params - task.learning_rate * landscape.grad(params)
            if not np.all(np.isfinite(params)):
                raise ValueError(f"GD diverged before step {step + 1}")
    return snapshots


def _rmsprop_checkpoints(task: EdgeOfStabilityTask) -> tuple[list[FloatArray], list[FloatArray]]:
    """RMSProp iterates and the second-moment averages that precondition their steps.

    Written out independently of ``optimizers/rmsprop.py`` with the same float64
    operation order, so the trajectory is reproduced bit for bit. At checkpoint
    ``k`` it returns ``theta_k`` and ``v_{k+1} = rho v_k + (1 - rho) g(theta_k)^2``.
    """
    landscape = _landscape(task)
    eta, rho, eps = task.rmsprop_learning_rate, task.rmsprop_rho, task.rmsprop_epsilon
    params = task.initial_params.copy()
    square_avg = np.zeros_like(params)
    wanted = set(task.checkpoints)
    snapshots, preconditioners = [], []
    for step in range(task.steps + 1):
        gradient = landscape.grad(params)
        next_avg = rho * square_avg + (1.0 - rho) * gradient**2
        if step in wanted:
            snapshots.append(params.copy())
            preconditioners.append(next_avg.copy())
        if step < task.steps:
            params = params - eta * gradient / (np.sqrt(next_avg) + eps)
            square_avg = next_avg
            if not np.all(np.isfinite(params)):
                raise ValueError(f"RMSProp diverged before step {step + 1}")
    return snapshots, preconditioners


def rmsprop_rise_index(checkpoints: Sequence[int], rho: float) -> int:
    """First checkpoint at or after RMSProp's averaging time ``1/(1 - rho)`` steps.

    Before it ``v`` is dominated by its zero initialization (no bias correction),
    so the preconditioned ratio is inflated. Falls back to the last checkpoint.
    """
    warmup = 1.0 / (1.0 - rho)
    for index, step in enumerate(checkpoints):
        if step >= warmup:
            return index
    return len(checkpoints) - 1


def classify(
    ratios: FloatArray, losses: FloatArray, stationary_start: bool, rise_index: int = 0
) -> str:
    """The P17 decision rule shared by the reference and the checker.

    The ratio must start below 0.9 at checkpoint ``rise_index``: 0 for GD
    (part a), ``rmsprop_rise_index`` for RMSProp (part b).
    """
    if stationary_start:
        return NOT_APPLICABLE
    median = float(np.median(ratios[-TAIL:]))
    observed = (
        ratios[rise_index] < INITIAL_RATIO_BELOW
        and BAND[0] <= median <= BAND[1]
        and float(np.mean(losses[-TAIL:])) < losses[0]
    )
    return OBSERVED if observed else NOT_OBSERVED


def _decision_margin(ratios: FloatArray, losses: FloatArray, rise_index: int = 0) -> float:
    median = float(np.median(ratios[-TAIL:]))
    return min(
        abs(ratios[rise_index] - INITIAL_RATIO_BELOW),
        abs(median - BAND[0]),
        abs(median - BAND[1]),
        abs(float(np.mean(losses[-TAIL:])) - losses[0]),
    )


class P17EdgeOfStability:
    metadata = ProblemMetadata(
        problem_id="P17",
        owner="D",
        kind="anchor",
        status="verified",
        title="MLP sharpness at the edge of stability",
        dependency="WP A: GD",
        optimizers=("gd", "rmsprop"),
        landscapes=("mlp",),
        source=(
            "Lecturer PDF p. 6; Cohen et al. (2021), arXiv:2103.00065, Sections 2-3; "
            "Cohen et al. (2022), arXiv:2207.14484, Sections 2 and 4"
        ),
        invariant_names=("hvp-eigenvalue", "edge-of-stability", "rmsprop-preconditioned-edge"),
    )

    # ------------------------------------------------------------- generation
    def generate(self, seed: int) -> EdgeOfStabilityTask:
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        landscape = MlpLandscape()
        return EdgeOfStabilityTask(
            case="regular",
            seed=int(seed),
            learning_rate=REGULAR_LEARNING_RATE,
            steps=REGULAR_STEPS,
            checkpoint_every=REGULAR_CHECKPOINT_EVERY,
            inputs=landscape.inputs,
            targets=landscape.targets,
            hidden_width=REGULAR_WIDTH,
            initial_params=np.random.default_rng(int(seed)).normal(0.0, INIT_SCALE, 8),
            probe_params=np.zeros((0, 8)),
            **_RMSPROP_REGULAR,
        )

    def adversarial_cases(self) -> Sequence[AdversarialCase]:
        saddle = dict(
            inputs=np.array([[1.0]]),
            targets=np.array([1.0]),
            hidden_width=1,
            initial_params=np.zeros(2),
            learning_rate=0.1,
            checkpoint_every=50,
            **_RMSPROP_REGULAR,
        )
        return (
            AdversarialCase(
                case_id="a1-exact-saddle",
                category="degenerate",
                task=EdgeOfStabilityTask(
                    case="exact-saddle", seed=0, steps=100,
                    probe_params=np.zeros((0, 2)), **saddle,
                ),
                rationale=(
                    "v tanh(w x), sample (1, 1), origin: zero gradient, Hessian "
                    "[[0, -1], [-1, 0]]. GD stays fixed; sharpness 1 against threshold "
                    "2/eta = 20. RMSProp: g = 0 keeps v = 0, so P = epsilon I and the "
                    "preconditioned sharpness is 1/epsilon = 1e8 (ratio 5e5) while "
                    "nothing moves. Expect edge_of_stability_not_applicable for both."
                ),
            ),
            AdversarialCase(
                case_id="a2-saddle-sign-of-top-eigenvalue",
                category="reasoning-breaking",
                task=EdgeOfStabilityTask(
                    case="saddle-bad-start", seed=1, steps=0,
                    probe_params=np.zeros((0, 2)), **saddle,
                ),
                rationale=(
                    "Same saddle, one checkpoint. Unshifted power iteration from "
                    "(1, 1)/sqrt(2) stays at Rayleigh quotient -1 with zero residual; "
                    "|-1| matches the true top eigenvalue +1 in magnitude only. The "
                    "checker must reject -1 and reject +1 paired with that vector."
                ),
            ),
            AdversarialCase(
                case_id="a3-near-saddle-quartic",
                category="degenerate",
                task=EdgeOfStabilityTask(
                    case="near-saddle", seed=2, steps=100,
                    inputs=np.array([[1.0], [2.0]]),
                    targets=np.array([1.0, -0.5]),
                    hidden_width=1,
                    initial_params=np.zeros(2),
                    learning_rate=0.1,
                    checkpoint_every=50,
                    probe_params=np.array([[0.05, 0.01], [0.05, -0.01]]),
                    **_RMSPROP_REGULAR,
                ),
                rationale=(
                    "Samples (1, 1), (2, -0.5): gradient and Hessian vanish at the "
                    "origin, so the second-order test is silent. Along v = c w the loss "
                    "changes by (1.25 c^2 - 0.5 c) w^4: a decrease at (0.05, 0.01), an "
                    "increase at (0.05, -0.01). Sharpness is 0 without normalizing a "
                    "zero vector; expect edge_of_stability_not_applicable."
                ),
            ),
        )

    # -------------------------------------------------------------- reference
    def reference_solution(self, task: EdgeOfStabilityTask) -> dict[str, Any]:
        landscape = _landscape(task)
        snapshots = _gd_checkpoint_params(task)
        losses, eigenvalues, vectors, residuals = [], [], [], []
        for step, params in zip(task.checkpoints, snapshots):
            estimate = sharpness.top_eigenpair(
                sharpness.hessian_operator(landscape, params),
                landscape.num_params,
                task.seed,
                step,
            )
            if estimate.status != "converged":
                raise ValueError(f"sharpness estimate unresolved at step {step}")
            losses.append(landscape.loss(params))
            eigenvalues.append(estimate.eigenvalue)
            vectors.append(estimate.eigenvector)
            residuals.append(estimate.residual)
        losses_arr = np.array(losses)
        ratios = task.learning_rate * np.array(eigenvalues) / 2.0
        stationary = _stationary_start(task, landscape)
        base = landscape.loss(task.initial_params)
        return {
            "losses": losses_arr,
            "sharpness": np.array(eigenvalues),
            "eigenvectors": np.array(vectors).reshape(len(task.checkpoints), landscape.num_params),
            "residuals": np.array(residuals),
            "ratios": ratios,
            "probe_loss_changes": np.array(
                [landscape.loss(probe) - base for probe in task.probe_params]
            ),
            "classification": classify(ratios, losses_arr, stationary),
            "rmsprop": _rmsprop_reference(task, landscape, stationary),
        }

    def incorrect_submissions(self, task: EdgeOfStabilityTask) -> Sequence[Any]:
        reference = self.reference_solution(task)
        wrong: list[dict[str, Any]] = []
        if task.case == "saddle-bad-start":
            start = np.array([[1.0, 1.0]]) / np.sqrt(2.0)
            unshifted = {**reference, "sharpness": np.array([-1.0]), "eigenvectors": start,
                         "residuals": np.array([0.0]), "ratios": np.array([-task.learning_rate / 2])}
            magnitude = {**reference, "sharpness": np.array([1.0]), "eigenvectors": start,
                         "residuals": np.array([0.0])}
            return (unshifted, magnitude)
        if np.any(reference["ratios"] != 0.0):
            wrong.append({**reference, "ratios": 2.0 * reference["ratios"]})  # eta*lambda, no /2
        if task.probe_params.size:
            probes = reference["probe_loss_changes"]
            # Claiming a local minimum at the origin flips every probe sign.
            wrong.append({**reference, "probe_loss_changes": -probes})
            # Truncated Taylor term (1.25 c^2 - 0.5 c) w^4 instead of the exact loss.
            w, v = task.probe_params[:, 0], task.probe_params[:, 1]
            c = v / w
            wrong.append({**reference, "probe_loss_changes": (1.25 * c * c - 0.5 * c) * w**4})
        wrong.append({**reference, "losses": 2.0 * reference["losses"]})  # MSE, not half MSE
        wrong.append({**reference, "eigenvectors": 2.0 * reference["eigenvectors"]})
        flipped = {OBSERVED: NOT_OBSERVED, NOT_OBSERVED: OBSERVED, NOT_APPLICABLE: OBSERVED}
        wrong.append({**reference, "classification": flipped[reference["classification"]]})
        wrong.extend(_incorrect_rmsprop(task, reference))
        return tuple(wrong)

    # ---------------------------------------------------------------- checker
    def check(self, submission: Any, task: EdgeOfStabilityTask) -> CheckResult:
        started = time.perf_counter()
        names = self.metadata.invariant_names
        landscape = _landscape(task)
        count, dim = len(task.checkpoints), landscape.num_params
        try:
            parsed = _parse_submission(submission, count, dim, len(task.probe_params))
        except ValueError as error:
            failed = InvariantResult(passed=False, message=f"invalid submission: {error}")
            return CheckResult(
                passed=False, score=0.0, invariants={name: failed for name in names},
                case_id=task.case, runtime_seconds=time.perf_counter() - started,
                diagnostics={"error": str(error)},
            )

        snapshots = _gd_checkpoint_params(task)
        ref_losses = np.array([landscape.loss(p) for p in snapshots])
        hessians = [landscape.hessian(p) for p in snapshots]
        ref_eigenvalues = np.array([sharpness.dense_top_eigenpair(h)[0] for h in hessians])
        stationary = _stationary_start(task, landscape)

        eigen = _check_eigenpairs(parsed, hessians, ref_eigenvalues)
        edge = _check_edge(parsed, task, landscape, ref_losses, ref_eigenvalues, stationary)
        rms_params, rms_avgs = _rmsprop_checkpoints(task)
        rms_losses = np.array([landscape.loss(p) for p in rms_params])
        rms_matrices = [
            sharpness.dense_preconditioned_matrix(landscape.hessian(p), v, task.rmsprop_epsilon)
            for p, v in zip(rms_params, rms_avgs)
        ]
        rms_eigenvalues = np.array([sharpness.dense_top_eigenpair(m)[0] for m in rms_matrices])
        rmsprop = _check_rmsprop(
            parsed["rmsprop"], task, rms_matrices, rms_losses, rms_eigenvalues, stationary
        )
        invariants = {names[0]: eigen, names[1]: edge, names[2]: rmsprop}
        passed_count = sum(result.passed for result in invariants.values())
        ref_ratios = task.learning_rate * ref_eigenvalues / 2.0
        rms_ratios = task.rmsprop_learning_rate * rms_eigenvalues / 2.0
        return CheckResult(
            passed=passed_count == len(invariants),
            score=passed_count / len(invariants),
            invariants=invariants,
            case_id=task.case,
            runtime_seconds=time.perf_counter() - started,
            diagnostics={
                "reference_classification": classify(ref_ratios, ref_losses, stationary),
                "reference_ratios": ref_ratios,
                "stability_threshold": 2.0 / task.learning_rate,
                "rmsprop_reference_classification": classify(
                    rms_ratios, rms_losses, stationary, _rise_index(task)
                ),
                "rmsprop_reference_ratios": rms_ratios,
                "rmsprop_stability_threshold": 2.0 / task.rmsprop_learning_rate,
            },
        )


# ------------------------------------------------------------------ helpers
def _rise_index(task: EdgeOfStabilityTask) -> int:
    return rmsprop_rise_index(task.checkpoints, task.rmsprop_rho)


def _stationary_start(task: EdgeOfStabilityTask, landscape: MlpLandscape) -> bool:
    gradient = landscape.grad(task.initial_params)
    return bool(np.linalg.norm(gradient) <= STATIONARY_GRADIENT_NORM)


def _rmsprop_reference(
    task: EdgeOfStabilityTask, landscape: MlpLandscape, stationary: bool
) -> dict[str, Any]:
    """Part (b) by the registered optimizer and the HVP estimator.

    The step taken from ``theta_k`` returns ``v_{k+1}``, the preconditioner of
    checkpoint ``k``; at the last checkpoint that step is taken only for ``v``.
    """
    optimizer = RMSProp(task.rmsprop_learning_rate, task.rmsprop_rho, task.rmsprop_epsilon)
    params = task.initial_params.copy()
    state = optimizer.initialize(params)
    wanted = set(task.checkpoints)
    losses, eigenvalues, vectors, residuals = [], [], [], []
    for step in range(task.steps + 1):
        result = optimizer.step(
            params, state, lambda p, _data: landscape.grad(p), StepContext(step=step + 1)
        )
        if step in wanted:
            estimate = sharpness.top_eigenpair(
                sharpness.preconditioned_operator(
                    landscape, params, result.state["square_avg"], task.rmsprop_epsilon
                ),
                landscape.num_params,
                task.seed,
                step,
            )
            if estimate.status != "converged":
                raise ValueError(f"preconditioned sharpness unresolved at step {step}")
            losses.append(landscape.loss(params))
            eigenvalues.append(estimate.eigenvalue)
            vectors.append(estimate.eigenvector)
            residuals.append(estimate.residual)
        params, state = result.params, result.state
    losses_arr = np.array(losses)
    ratios = task.rmsprop_learning_rate * np.array(eigenvalues) / 2.0
    return {
        "losses": losses_arr,
        "sharpness": np.array(eigenvalues),
        "eigenvectors": np.array(vectors).reshape(len(task.checkpoints), landscape.num_params),
        "residuals": np.array(residuals),
        "ratios": ratios,
        "classification": classify(ratios, losses_arr, stationary, _rise_index(task)),
    }


def _incorrect_rmsprop(
    task: EdgeOfStabilityTask, reference: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Wrong part (b) answers, each paired with an otherwise correct submission."""
    landscape = _landscape(task)
    part = reference["rmsprop"]
    params, next_avgs = _rmsprop_checkpoints(task)
    eta, rho, eps = task.rmsprop_learning_rate, task.rmsprop_rho, task.rmsprop_epsilon
    hessians = [landscape.hessian(p) for p in params]

    def with_part(values: Mapping[str, Any]) -> dict[str, Any]:
        return {**reference, "rmsprop": {**part, **values}}

    def eigen_answer(matrices: Sequence[FloatArray]) -> dict[str, Any]:
        pairs = [sharpness.dense_top_eigenpair(m) for m in matrices]
        values = np.array([value for value, _ in pairs])
        vectors = np.array([vector for _, vector in pairs])
        residuals = np.array(
            [np.linalg.norm(m @ q - lam * q) for m, (lam, q) in zip(matrices, pairs)]
        )
        return {"sharpness": values, "eigenvectors": vectors, "residuals": residuals,
                "ratios": eta * values / 2.0}

    def distinct(answer: Mapping[str, Any]) -> bool:
        # A variant equal to the reference within tolerance is not wrong on this
        # task: at A1 g = 0 makes v_k = v_{k+1}; at A3 H = 0 makes every variant 0.
        gap = np.abs(answer["sharpness"] - part["sharpness"])
        return bool(np.any(gap > EIGENVALUE_RTOL * np.maximum(1.0, np.abs(part["sharpness"]))))

    # Unpreconditioned sharpness lambda_max(H): GD's quantity, not RMSProp's.
    raw = eigen_answer(hessians)
    # epsilon inside the square root: P = sqrt(v + epsilon).
    inside = eigen_answer([
        h / np.sqrt(np.outer(np.sqrt(v + eps), np.sqrt(v + eps)))
        for h, v in zip(hessians, next_avgs)
    ])
    # Stale preconditioner v_k, before the gradient at theta_k is averaged in.
    stale_avgs = [(v - (1.0 - rho) * landscape.grad(p) ** 2) / rho for p, v in zip(params, next_avgs)]
    stale = eigen_answer([
        sharpness.dense_preconditioned_matrix(h, np.maximum(v, 0.0), eps)
        for h, v in zip(hessians, stale_avgs)
    ])
    wrong = [with_part(answer) for answer in (raw, inside, stale) if distinct(answer)]
    wrong.append(with_part({"losses": 2.0 * part["losses"]}))
    if part["classification"] == NOT_APPLICABLE:
        # A ratio far above 1 at a point that never moves is not instability.
        wrong.append(with_part({"classification": NOT_OBSERVED}))
    flipped = {OBSERVED: NOT_OBSERVED, NOT_OBSERVED: OBSERVED, NOT_APPLICABLE: OBSERVED}
    wrong.append(with_part({"classification": flipped[part["classification"]]}))
    return wrong


def _parse_arrays(
    submission: Any, keys: Sequence[str], shapes: Mapping[str, tuple[int, ...]], prefix: str = ""
) -> dict[str, Any]:
    if not isinstance(submission, Mapping):
        raise ValueError(f"{prefix or 'submission'} must be a mapping")
    parsed: dict[str, Any] = {}
    for key in keys:
        name = prefix + key
        if key not in submission:
            raise ValueError(f"missing {name}")
        try:
            value = np.asarray(submission[key])
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name} must be numeric") from error
        # Only real numbers count: text such as "0.5" and bools are malformed.
        if value.dtype.kind not in "iuf":
            raise ValueError(f"{name} must contain real numbers")
        value = value.astype(np.float64)
        if value.shape != shapes[key]:
            raise ValueError(f"{name} must have shape {shapes[key]}, got {value.shape}")
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must be finite")
        parsed[key] = value
    label = submission.get("classification")
    if label not in LABELS:
        raise ValueError(f"{prefix}classification must be one of {LABELS}")
    parsed["classification"] = label
    return parsed


def _parse_submission(submission: Any, count: int, dim: int, probes: int) -> dict[str, Any]:
    shapes = {
        "losses": (count,), "sharpness": (count,), "eigenvectors": (count, dim),
        "residuals": (count,), "ratios": (count,), "probe_loss_changes": (probes,),
    }
    parsed = _parse_arrays(submission, SUBMISSION_ARRAYS, shapes)
    if "rmsprop" not in submission:
        raise ValueError("missing rmsprop")
    parsed["rmsprop"] = _parse_arrays(submission["rmsprop"], RMSPROP_ARRAYS, shapes, "rmsprop.")
    return parsed


def _close(actual: FloatArray, expected: FloatArray) -> bool:
    return bool(np.all(np.abs(actual - expected) <= VALUE_ATOL + VALUE_RTOL * np.abs(expected)))


def _check_eigenpairs(
    parsed: Mapping[str, Any], hessians: Sequence[FloatArray], ref_eigenvalues: FloatArray
) -> InvariantResult:
    failures = []
    worst_error = 0.0
    for k, (hessian, ref) in enumerate(zip(hessians, ref_eigenvalues)):
        q, lam = parsed["eigenvectors"][k], float(parsed["sharpness"][k])
        scale = max(1.0, abs(lam))
        residual = float(np.linalg.norm(hessian @ q - lam * q))
        error = abs(lam - ref) / max(1.0, abs(ref))
        worst_error = max(worst_error, error)
        if abs(float(np.linalg.norm(q)) - 1.0) > UNIT_NORM_TOL:
            failures.append(f"checkpoint {k}: eigenvector is not unit length")
        elif residual > RESIDUAL_TOL * scale:
            failures.append(f"checkpoint {k}: residual {residual:.2e} exceeds tolerance")
        elif abs(float(parsed["residuals"][k]) - residual) > RESIDUAL_REPORT_TOL * scale:
            failures.append(f"checkpoint {k}: reported residual disagrees with recomputation")
        elif error > EIGENVALUE_RTOL:
            failures.append(f"checkpoint {k}: eigenvalue {lam:.6g} is not the top {ref:.6g}")
    return InvariantResult(
        passed=not failures,
        expected=ref_eigenvalues,
        actual=parsed["sharpness"],
        tolerance=EIGENVALUE_RTOL,
        message="; ".join(failures[:3]) or f"worst relative eigenvalue error {worst_error:.1e}",
    )


def _check_edge(
    parsed: Mapping[str, Any],
    task: EdgeOfStabilityTask,
    landscape: MlpLandscape,
    ref_losses: FloatArray,
    ref_eigenvalues: FloatArray,
    stationary: bool,
) -> InvariantResult:
    failures = []
    eta = task.learning_rate
    ref_ratios = eta * ref_eigenvalues / 2.0
    ratio_tol = (eta / 2.0) * EIGENVALUE_RTOL * np.maximum(1.0, np.abs(ref_eigenvalues))
    if not _close(parsed["losses"], ref_losses):
        failures.append("checkpoint losses disagree with the GD replay (half MSE)")
    if np.any(np.abs(parsed["ratios"] - ref_ratios) > ratio_tol):
        failures.append("ratios are not eta * lambda_max / 2")
    base = landscape.loss(task.initial_params)
    ref_probes = np.array([landscape.loss(p) - base for p in task.probe_params])
    if not _close(parsed["probe_loss_changes"], ref_probes):
        failures.append("probe loss changes disagree with the exact loss")
    expected, label_failure = _check_label(parsed, ref_ratios, ref_losses, stationary, 0)
    failures.extend(label_failure)
    return InvariantResult(
        passed=not failures,
        expected=expected,
        actual=parsed["classification"],
        tolerance=float(ratio_tol.max()) if ratio_tol.size else None,
        message="; ".join(failures) or f"classification {expected}",
    )


def _check_label(
    parsed: Mapping[str, Any],
    ref_ratios: FloatArray,
    ref_losses: FloatArray,
    stationary: bool,
    rise_index: int,
) -> tuple[str, list[str]]:
    expected = classify(ref_ratios, ref_losses, stationary, rise_index)
    label = parsed["classification"]
    tie = (
        not stationary
        and _decision_margin(ref_ratios, ref_losses, rise_index) < LABEL_TIE_MARGIN
        and label == classify(parsed["ratios"], parsed["losses"], stationary, rise_index)
    )
    if label != expected and not tie:
        return expected, [f"classification {label!r}, expected {expected!r}"]
    return expected, []


def _check_rmsprop(
    parsed: Mapping[str, Any],
    task: EdgeOfStabilityTask,
    matrices: Sequence[FloatArray],
    ref_losses: FloatArray,
    ref_eigenvalues: FloatArray,
    stationary: bool,
) -> InvariantResult:
    """Part (b): eigenpairs of ``D H D``, RMSProp losses, ratios and label."""
    eigen = _check_eigenpairs(parsed, matrices, ref_eigenvalues)
    failures = [] if eigen.passed else [f"preconditioned eigenpairs: {eigen.message}"]
    eta = task.rmsprop_learning_rate
    ref_ratios = eta * ref_eigenvalues / 2.0
    ratio_tol = (eta / 2.0) * EIGENVALUE_RTOL * np.maximum(1.0, np.abs(ref_eigenvalues))
    if not _close(parsed["losses"], ref_losses):
        failures.append("checkpoint losses disagree with the RMSProp replay (half MSE)")
    if np.any(np.abs(parsed["ratios"] - ref_ratios) > ratio_tol):
        failures.append("ratios are not eta * lambda_max(P^-1 H) / 2")
    expected, label_failure = _check_label(
        parsed, ref_ratios, ref_losses, stationary, _rise_index(task)
    )
    failures.extend(label_failure)
    return InvariantResult(
        passed=not failures,
        expected=expected,
        actual=parsed["classification"],
        tolerance=float(ratio_tol.max()) if ratio_tol.size else None,
        message="; ".join(failures) or f"classification {expected}; {eigen.message}",
    )


register_problem(P17EdgeOfStability())
