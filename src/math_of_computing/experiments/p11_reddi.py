"""Compare bias-corrected Adam and original Reddi AMSGrad on P11."""

import math
from time import perf_counter

from math_of_computing.core import ExperimentResult
from math_of_computing.environment import OptimizationEnvironment
from math_of_computing.experiments.registry import register_experiment
from math_of_computing.landscapes.reddi_online import ReddiOnlineLandscape
from math_of_computing.optimizers.adam import Adam
from math_of_computing.optimizers.amsgrad import AMSGrad
from math_of_computing.problems.p11_reddi import P11Reddi


class P11Experiment:
    problem_id = "P11"

    def run(self, seed: int) -> ExperimentResult:
        started = perf_counter()
        problem = P11Reddi()
        task = {
            **problem.generate(seed),
            "algorithm_convention": "bias-corrected-adam-vs-reddi-amsgrad",
            "eps": 1e-8,
        }
        landscape = ReddiOnlineLandscape(
            c_value=task["c_value"],
            negative_slope=task["negative_slope"],
            period=task["period"],
            bound=task["bound"],
            init_value=task["x1"],
        )
        options = dict(
            learning_rate=task["alpha"],
            beta1=task["beta1"],
            beta2=task["beta2"],
            eps=task["eps"],
        )
        optimum = landscape.optimal_point
        horizon = task["horizon"]
        submission = {
            "optimum_unique": True,
            "x_star": float(optimum[0]),
            "counterexample_active": landscape.expected_slope > 0,
        }
        traces = {}
        for optimizer in (Adam(**options), AMSGrad(**options, variant="reddi-original")):
            env = OptimizationEnvironment(
                optimizer, landscape, context_factory=landscape.make_context_factory()
            )
            state = env.reset(seed)
            iterates = [float(state.params[0])]
            online_losses = []
            cumulative_regret = []
            regret = 0.0
            for t in range(1, horizon + 1):
                # Online loss uses the iterate before the round's update.
                loss = landscape.loss(state.params, t)
                regret += loss - landscape.loss(optimum, t)
                online_losses.append(loss)
                cumulative_regret.append(regret)
                state = env.step({"learning_rate": task["alpha"] / math.sqrt(t)}).state
                iterates.append(float(state.params[0]))

            name = optimizer.name
            submission[f"{name}_final_x"] = iterates[-1]
            submission[f"{name}_regret"] = regret
            submission[f"{name}_avg_regret"] = regret / horizon
            if name == "adam":
                submission["adam_min_x"] = min(iterates)
            traces[name] = {
                "iterates": iterates,
                "online_losses": online_losses,
                "cumulative_regret": cumulative_regret,
            }

        check = problem.check(submission, task)
        return ExperimentResult(
            problem_id=self.problem_id,
            seed=seed,
            configuration={
                **task,
                "learning_rate_schedule": "alpha / sqrt(t)",
                "iterations_per_optimizer": horizon,
                "gradient_evaluations_per_optimizer": horizon,
            },
            metrics={
                **submission,
                "traces": traces,
                "checker": {
                    "passed": check.passed,
                    "score": check.score,
                    "invariants": {name: item.passed for name, item in check.invariants.items()},
                },
            },
            runtime_seconds=perf_counter() - started,
        )


register_experiment(P11Experiment())
