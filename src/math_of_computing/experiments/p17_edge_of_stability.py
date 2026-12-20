"""P17 experiment: sharpness trajectories of GD and RMSProp on the small MLP.

The P17 checker verifies one fixed configuration per task. This experiment
collects the longer evidence behind it: a learning-rate sweep for each
optimizer, run through the registered ``gd``/``rmsprop`` and ``mlp`` adapters
and the shared ``OptimizationEnvironment``.

At every checkpoint ``k`` it records the loss and, by the shifted HVP power
iteration of ``problems/_sharpness.py``,

* ``sharpness``: ``lambda_max(H(theta_k))``;
* ``preconditioned_sharpness`` (RMSProp only): ``lambda_max(P_k^{-1} H)`` with
  ``P_k = diag(sqrt(v_{k+1}) + epsilon)``, the preconditioner of the step taken
  from ``theta_k`` (the P17 part (b) convention);
* ``ratio``: ``eta * lambda / 2`` for the quantity that governs stability
  (``sharpness`` for GD, ``preconditioned_sharpness`` for RMSProp); 1 is the
  threshold ``2/eta``.

Every estimate is compared with ``numpy.linalg.eigh`` of the dense matrix and
the worst relative error is reported; an unresolved estimate is replaced by
the dense value and counted. A run whose iterate, loss or Hessian becomes
non-finite is reported as diverged with its partial record. An optimizer that
rejects the very first step is incompatible, not divergent: its arm is recorded
as ``incompatible`` with the error, and the other arm still runs. If ``gd`` is
not registered the GD arm is recorded as skipped, not substituted.

The packages name the step-size action differently (WP A's ``gd`` takes
``eta``; ``rmsprop`` takes ``learning_rate``), so the action key is chosen per
optimizer in ``STEP_SIZE_ACTION``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import time
from typing import Any

import numpy as np

from math_of_computing.core import ExperimentResult, FloatArray, Optimizer
from math_of_computing.environment import OptimizationEnvironment
from math_of_computing.experiments.registry import register_experiment
from math_of_computing.landscapes.mlp import MlpLandscape
from math_of_computing.landscapes.registry import get_landscape
from math_of_computing.optimizers.registry import get_optimizer
from math_of_computing.problems import _sharpness as sharpness
from math_of_computing.problems.p17_edge_of_stability import TAIL, classify, rmsprop_rise_index

GD_LEARNING_RATES = (0.25, 0.5, 1.0, 2.0)
RMSPROP_LEARNING_RATES = (0.0025, 0.005, 0.01, 0.02, 0.04)
STEPS = 3000
CHECKPOINT_EVERY = 25
EDGE_RATIO = 0.9  # first checkpoint at or after the rise checkpoint reaching this
TAIL_FRACTION = 0.2  # summary window: the last 20% of checkpoints
STATIONARY_GRADIENT_NORM = 1e-12
STEP_SIZE_ACTION = {"gd": "eta", "rmsprop": "learning_rate"}


class IncompatibleOptimizer(Exception):
    """The optimizer rejected the first step: an interface mismatch, not divergence."""


class P17EdgeOfStabilityExperiment:
    problem_id = "P17"

    def __init__(
        self,
        gd_learning_rates: Sequence[float] = GD_LEARNING_RATES,
        rmsprop_learning_rates: Sequence[float] = RMSPROP_LEARNING_RATES,
        steps: int = STEPS,
        checkpoint_every: int = CHECKPOINT_EVERY,
        optimizer_lookup: Callable[[str], Optimizer] = get_optimizer,
    ) -> None:
        if steps < 1 or checkpoint_every < 1 or steps % checkpoint_every:
            raise ValueError("steps must be a positive multiple of checkpoint_every")
        if (steps // checkpoint_every + 1) < TAIL:
            raise ValueError(f"need at least {TAIL} checkpoints")
        self.gd_learning_rates = tuple(float(eta) for eta in gd_learning_rates)
        self.rmsprop_learning_rates = tuple(float(eta) for eta in rmsprop_learning_rates)
        self.steps = int(steps)
        self.checkpoint_every = int(checkpoint_every)
        self.optimizer_lookup = optimizer_lookup

    def run(self, seed: int) -> ExperimentResult:
        started = time.perf_counter()
        landscape = get_landscape("mlp")
        if not isinstance(landscape, MlpLandscape):
            raise TypeError("the registered mlp landscape must provide a dense Hessian")
        arms: dict[str, Any] = {}
        for name, rates in (("gd", self.gd_learning_rates), ("rmsprop", self.rmsprop_learning_rates)):
            try:
                optimizer = self.optimizer_lookup(name)
            except KeyError as error:
                arms[name] = {"status": "skipped", "reason": f"optimizer not registered: {error}"}
                continue
            try:
                runs = [self._run_one(name, optimizer, landscape, eta, seed) for eta in rates]
            except IncompatibleOptimizer as error:
                arms[name] = {"status": "incompatible", "reason": str(error)}
                continue
            arms[name] = {"status": "completed", "runs": runs}
        configuration = {
            "landscape": "mlp",
            "hidden_width": landscape.hidden_width,
            "num_samples": landscape.num_samples,
            "initialization": "MlpLandscape.initialize(seed): normal(0, 0.1) per parameter",
            "gd_learning_rates": self.gd_learning_rates,
            "rmsprop_learning_rates": self.rmsprop_learning_rates,
            "rmsprop_rho_epsilon": _rmsprop_hyperparameters(arms, self.optimizer_lookup),
            "steps": self.steps,
            "checkpoint_every": self.checkpoint_every,
            "edge_ratio": EDGE_RATIO,
            "tail_fraction": TAIL_FRACTION,
            "estimator": "shifted HVP power iteration with block fallback (_sharpness.top_eigenpair)",
        }
        return ExperimentResult(
            problem_id=self.problem_id,
            seed=int(seed),
            configuration=configuration,
            metrics=arms,
            runtime_seconds=time.perf_counter() - started,
        )

    # ---------------------------------------------------------------- one run
    def _run_one(
        self,
        name: str,
        optimizer: Optimizer,
        landscape: MlpLandscape,
        eta: float,
        seed: int,
    ) -> dict[str, Any]:
        environment = OptimizationEnvironment(optimizer, landscape)
        params = environment.reset(seed).params
        action = {STEP_SIZE_ACTION[name]: eta}
        epsilon = float(getattr(optimizer, "epsilon", 0.0))
        stationary = bool(np.linalg.norm(landscape.grad(params)) <= STATIONARY_GRADIENT_NORM)

        losses = [landscape.loss(params)]
        checkpoints: list[int] = []
        record: dict[str, list[float]] = {
            "losses": [], "sharpness": [], "preconditioned_sharpness": [],
        }
        tally = {"worst_error": 0.0, "matvecs": 0, "unresolved": 0}
        status, diverged_at, gradient_evaluations = "completed", None, 0
        # One extra step at the end supplies v_{steps+1} for the last checkpoint.
        for step in range(self.steps + 1):
            try:
                with np.errstate(over="ignore", invalid="ignore"):
                    transition = environment.step(action)
                gradient_evaluations += 1
                if step % self.checkpoint_every == 0:
                    square_avg = (
                        transition.diagnostics["optimizer_state"]["square_avg"]
                        if name == "rmsprop" else None
                    )
                    values = _checkpoint(landscape, params, square_avg, epsilon, seed, step, tally)
                    checkpoints.append(step)
                    record["losses"].append(landscape.loss(params))
                    for key, value in values.items():
                        record[key].append(value)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                if gradient_evaluations == 0:
                    # A finite start cannot diverge before its first step: the
                    # optimizer rejected the call (e.g. an unknown action key).
                    raise IncompatibleOptimizer(
                        f"{name} rejected the first step: {type(error).__name__}: {error}"
                    ) from error
                # Non-finite iterate, loss or curvature: the run left the stable regime.
                status, diverged_at = "diverged", step + 1
                break
            if step == self.steps:
                break
            params = transition.state.params
            losses.append(transition.loss)

        governing = "preconditioned_sharpness" if name == "rmsprop" else "sharpness"
        count = len(checkpoints)
        ratios = eta * np.array(record[governing][:count]) / 2.0
        result: dict[str, Any] = {
            "optimizer": name,
            "learning_rate": eta,
            "stability_threshold": 2.0 / eta,
            "status": status,
            "diverged_at_step": diverged_at,
            "gradient_evaluations": gradient_evaluations,
            "hessian_vector_products": tally["matvecs"],
            "unresolved_estimates": tally["unresolved"],
            "estimator_max_relative_error": tally["worst_error"],
            "checkpoints": np.array(checkpoints),
            "losses": np.array(record["losses"]),
            "sharpness": np.array(record["sharpness"]),
            "ratios": ratios,
            "governing_sharpness": governing,
            "loss_initial": losses[0],
            "loss_final": losses[-1],
        }
        if name == "rmsprop":
            result["preconditioned_sharpness"] = np.array(record["preconditioned_sharpness"])
            result["raw_ratios"] = eta * np.array(record["sharpness"]) / 2.0
        if status == "completed":
            rise = (
                rmsprop_rise_index(checkpoints, float(getattr(optimizer, "rho")))
                if name == "rmsprop" else 0
            )
            result["rise_checkpoint_step"] = checkpoints[rise]
            result["rise_ratio"] = float(ratios[rise])
            result.update(_summary(ratios, np.array(record["losses"]), np.array(losses),
                                   checkpoints, rise, stationary))
            if name == "rmsprop":
                tail = _tail(result["raw_ratios"])
                result["raw_tail_median_ratio"] = float(np.median(tail))
        return result


def _checkpoint(
    landscape: MlpLandscape,
    params: FloatArray,
    square_avg: FloatArray | None,
    epsilon: float,
    seed: int,
    step: int,
    tally: dict[str, Any],
) -> dict[str, float]:
    """HVP estimates at one checkpoint, each compared with dense ``eigh``.

    An unresolved estimate is replaced by the dense value and counted in
    ``tally["unresolved"]``.
    """
    hessian = landscape.hessian(params)
    if not np.all(np.isfinite(hessian)):
        raise FloatingPointError("non-finite Hessian")
    jobs = [("sharpness", sharpness.hessian_operator(landscape, params), hessian)]
    if square_avg is not None:
        jobs.append((
            "preconditioned_sharpness",
            sharpness.preconditioned_operator(landscape, params, square_avg, epsilon),
            sharpness.dense_preconditioned_matrix(hessian, square_avg, epsilon),
        ))
    values = {}
    for key, operator, dense in jobs:
        reference = sharpness.dense_top_eigenpair(dense)[0]
        estimate = sharpness.top_eigenpair(operator, landscape.num_params, seed, step)
        tally["matvecs"] += estimate.matvecs
        if estimate.status != "converged" or estimate.eigenvalue is None:
            tally["unresolved"] += 1
            values[key] = reference
            continue
        error = abs(estimate.eigenvalue - reference) / max(1.0, abs(reference))
        tally["worst_error"] = max(tally["worst_error"], error)
        values[key] = estimate.eigenvalue
    return values


def _tail(values: FloatArray) -> FloatArray:
    return values[-max(TAIL, int(round(TAIL_FRACTION * len(values)))):]


def _summary(
    ratios: FloatArray,
    checkpoint_losses: FloatArray,
    step_losses: FloatArray,
    checkpoints: Sequence[int],
    rise_index: int,
    stationary: bool,
) -> dict[str, Any]:
    tail = _tail(ratios)
    # Searched from the rise checkpoint: before it RMSProp's ratio is inflated by v's warm-up.
    reached = np.flatnonzero(ratios[rise_index:] >= EDGE_RATIO)
    edge_step = int(checkpoints[rise_index + reached[0]]) if reached.size else None
    after = np.diff(step_losses[edge_step:]) if edge_step is not None else np.array([])
    return {
        "initial_ratio": float(ratios[0]),
        "tail_median_ratio": float(np.median(tail)),
        "tail_min_ratio": float(np.min(tail)),
        "tail_max_ratio": float(np.max(tail)),
        "first_edge_step": edge_step,
        # Non-monotone training at the edge: share of steps that raise the loss.
        "loss_increase_fraction_after_edge": float(np.mean(after > 0)) if after.size else None,
        "p17_classification": classify(ratios, checkpoint_losses, stationary, rise_index),
    }


def _rmsprop_hyperparameters(
    arms: Mapping[str, Any], lookup: Callable[[str], Optimizer]
) -> dict[str, float] | None:
    if arms.get("rmsprop", {}).get("status") != "completed":
        return None
    optimizer = lookup("rmsprop")
    return {"rho": float(getattr(optimizer, "rho")), "epsilon": float(getattr(optimizer, "epsilon"))}


register_experiment(P17EdgeOfStabilityExperiment())
