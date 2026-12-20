"""Reproducible P01 GD trajectory, measured against exact spectral rate."""
from time import perf_counter
import numpy as np
from math_of_computing.core import ExperimentResult, StepContext
from math_of_computing.experiments.registry import register_experiment
from math_of_computing.optimizers.gd import GradientDescent
from math_of_computing.landscapes.quadratic import QuadraticLandscape


class P01Experiment:
    problem_id='P01'
    def run(self,seed):
        t0=perf_counter(); mu,L=1.,20.
        H=np.diag([mu,L]); q=QuadraticLandscape(H)
        opt=GradientDescent(2/(mu+L)); x=q.initialize(seed)
        state=opt.initialize(x); losses=[q.loss(x)]
        for k in range(60):
            result=opt.step(x,state,q.grad,StepContext(k+1))
            x,state=result.params,result.state
            losses.append(q.loss(x))
        rho=(L-mu)/(L+mu)
        return ExperimentResult(self.problem_id,int(seed),{'mu':mu,'L':L,'eta':2/(mu+L),'steps':60},
                                {'losses':losses,'rate_theory':rho,'final_loss':losses[-1]},perf_counter()-t0)


register_experiment(P01Experiment())
