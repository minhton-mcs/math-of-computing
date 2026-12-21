"""Compare adaptive optimizers on a seeded logistic problem with known minimum."""

from time import perf_counter

import numpy as np

from math_of_computing.core import ExperimentResult
from math_of_computing.environment import OptimizationEnvironment
from math_of_computing.experiments.registry import register_experiment
from math_of_computing.landscapes.logistic_regression import LogisticRegressionLandscape
from math_of_computing.optimizers.adagrad import AdaGrad
from math_of_computing.optimizers.adam import Adam
from math_of_computing.optimizers.adamw import AdamW


class _UncorrectedAdam(Adam):
    """Adam without the 1 - beta**t divisions, kept local to this experiment as a control."""

    def _update(self, params, gradient, buffers, learning_rate, step):
        m = self.beta1 * buffers["m"] + (1 - self.beta1) * gradient
        v = self.beta2 * buffers["v"] + (1 - self.beta2) * np.square(gradient)
        return params - learning_rate * m / (np.sqrt(v) + self.eps), {"m": m, "v": v}


class AdaptiveLogisticExperiment:
    """P06 companion experiment. Training gradients can change between updates."""

    problem_id = "P06"

    def run(self, seed: int) -> ExperimentResult:
        started = perf_counter()
        rng = np.random.default_rng(seed)
        # Three independent logits, each with both labels, give a finite unique minimum.
        rows = np.array([[0., 0.], [1., 0.], [0., 1.]])
        size = 12
        counts = rng.integers([2, 8, 6], [5, 11, 9])
        labels = (np.arange(size) < counts[:, None]).astype(np.float64).ravel()
        landscape = LogisticRegressionLandscape(np.repeat(rows, size, axis=0), labels)
        probabilities = counts / size
        optimum = -float(np.mean(
            probabilities * np.log(probabilities)
            + (1 - probabilities) * np.log1p(-probabilities)
        ))

        steps, rate, decay = 150, 0.1, 0.1
        early_loss_steps = 35
        eps = 1e-8
        adam_options = dict(learning_rate=rate, beta1=0.9, beta2=0.999, eps=eps)
        methods = {
            "adagrad": AdaGrad(learning_rate=rate, eps=eps),
            "adam": Adam(**adam_options),
            "adam_uncorrected": _UncorrectedAdam(**adam_options),
            "adamw": AdamW(**adam_options, weight_decay=decay),
            "adamw_no_decay": AdamW(**adam_options, weight_decay=0.0),
        }
        metrics = {}
        for name, optimizer in methods.items():
            env = OptimizationEnvironment(optimizer, landscape)
            initial = env.reset(seed)
            losses = [landscape.loss(initial.params)]
            early_losses = [losses[0]]
            previous, previous_loss = initial.params, losses[0]
            step_sizes, increases = [], []
            for t in range(1, steps + 1):
                if t == 2:
                    second_gradient = landscape.grad(previous)
                transition = env.step()
                if t == 2:
                    second = transition
                step_sizes.append(float(np.max(np.abs(transition.state.params - previous))))
                if transition.loss > previous_loss:
                    increases.append(t)
                previous, previous_loss = transition.state.params, transition.loss
                if t <= early_loss_steps:
                    early_losses.append(transition.loss)
                if t % 10 == 0:
                    losses.append(transition.loss)

            final = transition.state.params
            gap = max(0.0, losses[-1] - optimum)
            metrics[name] = {
                "losses": losses,
                "early_losses": early_losses,
                "final_loss_gap": gap,
                "loss_gap_factor": (gap / (losses[0] - optimum)) ** (1 / steps),
                "final_param_norm": float(np.linalg.norm(final)),
                "final_gradient_norm": float(np.linalg.norm(landscape.grad(final))),
                "first_step_size": step_sizes[0],
                "max_step_size": max(step_sizes),
                "max_step_index": 1 + int(np.argmax(step_sizes)),
                "first_loss_increase": increases[0] if increases else None,
                "loss_increases_first_30": sum(t <= 30 for t in increases),
                "loss_increases": len(increases),
            }
            if isinstance(optimizer, Adam) and not isinstance(optimizer, _UncorrectedAdam):
                m = second.diagnostics["optimizer_state"]["m"]
                m_corrected = m / (1 - optimizer.beta1**2)
                metrics[name]["step_2_tracking_error"] = float(
                    np.linalg.norm(m_corrected - second_gradient)
                )

        return ExperimentResult(
            problem_id=self.problem_id,
            seed=seed,
            configuration={
                "landscape": landscape.name,
                "feature_rows": rows.tolist(),
                "samples_per_row": size,
                "positives_per_row": counts.tolist(),
                "minimum_loss": optimum,
                "iterations_per_optimizer": steps,
                "gradient_evaluations_per_optimizer": steps + 2,
                "training_gradients_per_optimizer": steps,
                "diagnostic_gradients_per_optimizer": 2,
                "loss_interval": 10,
                "early_loss_steps": early_loss_steps,
                "learning_rate": rate,
                "eps": eps,
                "beta1": adam_options["beta1"],
                "beta2": adam_options["beta2"],
                "adamw_weight_decay": decay,
            },
            metrics=metrics,
            runtime_seconds=perf_counter() - started,
        )


register_experiment(AdaptiveLogisticExperiment())
