"""Reproducible P02 experiment: compare GD and Polyak momentum."""
from time import perf_counter
import numpy as np
from math_of_computing.core import ExperimentResult, StepContext
from math_of_computing.experiments.registry import register_experiment
from math_of_computing.optimizers.gd import GradientDescent
from math_of_computing.optimizers.heavy_ball import HeavyBall
from math_of_computing.landscapes.quadratic import QuadraticLandscape


class P02Experiment:
    problem_id='P02'
    def run(self,seed):
        start=perf_counter(); mu,L=1.,100.
        q=QuadraticLandscape(np.diag([mu,L])); x0=q.initialize(seed)
        r=(np.sqrt(L)-np.sqrt(mu))/(np.sqrt(L)+np.sqrt(mu))
        gd = GradientDescent(2 / (L + mu))
        heavy_ball = HeavyBall(4 / (np.sqrt(L) + np.sqrt(mu))**2, r*r)
        variants = {"gd": gd, "heavy_ball": heavy_ball}
        steps = 80
        curves={}
        for name,opt in variants.items():
            x=x0.copy(); state=opt.initialize(x); losses=[q.loss(x)]
            for k in range(steps):
                result=opt.step(x,state,q.grad,StepContext(k+1))
                x,state=result.params,result.state
                losses.append(q.loss(x))
            curves[name]=losses
        configuration = {
            "mu": mu, "L": L, "iterations": steps,
            "gradient_evaluations_per_optimizer": steps,
            "hyperparameters": {
                "gd": {"eta": gd.eta},
                "heavy_ball": {"eta": heavy_ball.eta, "beta": heavy_ball.beta},
            },
        }
        metrics = {"losses": curves, "gd_rate": (L-mu)/(L+mu), "hb_rate": r}
        return ExperimentResult(self.problem_id, int(seed), configuration, metrics, perf_counter() - start)


register_experiment(P02Experiment())
