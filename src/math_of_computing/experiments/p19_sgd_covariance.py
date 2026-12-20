"""P19 experiment: does constant-step SGD's empirical covariance match the Lyapunov prediction?

Runs the registered ``sgd`` adapter through ``OptimizationEnvironment`` on the
unregistered ``StochasticQuadratic`` wrapper. Two configurations share a seed:

* Gaussian minibatch noise: compare the time-averaged iterate covariance after
  burn-in with the discrete Lyapunov solution, and with the small-step
  continuous (Ornstein-Uhlenbeck) approximation that drops ``eta^2 H Sigma H``.
* Cauchy noise (lecturer edge case): track the running sample variance; with no
  finite second moment it should not settle on any value.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.linalg import solve_continuous_lyapunov, solve_discrete_lyapunov

from math_of_computing.core import ExperimentResult
from math_of_computing.environment import OptimizationEnvironment
from math_of_computing.experiments.registry import register_experiment
from math_of_computing.landscapes.quadratic import StochasticQuadratic
from math_of_computing.optimizers.sgd import SGD

H = np.diag([1.0, 3.0])
NOISE_COV = np.array([[1.0, 0.4], [0.4, 1.0]])
ETA = 0.4            # multipliers 1 - eta*lambda = 0.6 and -0.2
BATCH = 2
BURN_IN = 200


def _trajectory(landscape, eta, steps, seed):
    env = OptimizationEnvironment(SGD(learning_rate=eta), landscape, context_factory=landscape.sample_noise)
    env.reset(seed)
    xs = np.empty((steps, landscape.H.shape[0]))
    for t in range(steps):
        xs[t] = env.step().state.params
    return xs


class P19Experiment:
    problem_id = "P19"

    def __init__(self, steps: int = 20_000):
        self.steps = int(steps)

    def run(self, seed: int) -> ExperimentResult:
        started = perf_counter()
        gauss = StochasticQuadratic(H, noise_cov=NOISE_COV, batch_size=BATCH)
        xs = _trajectory(gauss, ETA, self.steps, seed)[BURN_IN:]
        empirical = xs.T @ xs / len(xs)  # the stationary mean is exactly 0
        Qd = ETA ** 2 * NOISE_COV / BATCH
        discrete = solve_discrete_lyapunov(np.eye(2) - ETA * H, Qd)
        continuous = solve_continuous_lyapunov(H, ETA * NOISE_COV / BATCH)
        rel = lambda M: float(np.linalg.norm(M - empirical) / np.linalg.norm(empirical))

        cauchy = StochasticQuadratic(np.array([[1.0]]), batch_size=1, noise_model="cauchy")
        cx = _trajectory(cauchy, 0.5, self.steps, seed)[:, 0]
        checkpoints = [n for n in (100, 1_000, 5_000, 10_000, 20_000, 50_000) if n <= len(cx)]
        running_var = [float(np.mean(cx[:n] ** 2)) for n in checkpoints]

        return ExperimentResult(
            self.problem_id, int(seed),
            {"H": H.tolist(), "noise_cov": NOISE_COV.tolist(), "eta": ETA, "batch_size": BATCH,
             "steps": self.steps, "gradient_evaluations_per_noise_model": self.steps,
             "burn_in": BURN_IN, "cauchy": {"H": 1.0, "eta": 0.5, "scale": 1.0}},
            {"empirical_cov": empirical.tolist(), "lyapunov_cov": discrete.tolist(),
             "continuous_approx_cov": continuous.tolist(),
             "rel_error_lyapunov": rel(discrete), "rel_error_continuous": rel(continuous),
             "cauchy_checkpoints": checkpoints, "cauchy_running_second_moment": running_var},
            perf_counter() - started,
        )


register_experiment(P19Experiment())
