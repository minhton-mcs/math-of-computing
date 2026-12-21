"""P04: L-smooth descent lemma, and intentionally invalid large-step condition."""
import numpy as np
from math_of_computing.core import ProblemMetadata
from math_of_computing.problems.registry import register_problem
from ._package_a_common import task_for, edge, spectrum, checked, wrong, numeric_close


class P04DescentInequality:
    metadata=ProblemMetadata("P04","A","anchor","implemented","GD monotone decrease from L-smoothness", "Independent",
                             ("gd",), ("quadratic",),"Boyd & Vandenberghe, Convex Optimization §9.3", ("quadratic-identity","descent-bound"))
    def generate(self,seed):
        t=task_for("P04",seed)
        _,L=spectrum(t)
        t["eta"]=0.8/L
        return t
    def adversarial_cases(self):
        return (edge("P04","psd-flat-direction","degenerate","non-strongly convex still L-smooth",[0.,8.],[1.,1.],eta=1./8.),
                edge("P04","step-too-large","reasoning-breaking","outside 1/L bound; at >2/L may increase",[1.,8.],[0.,1.],eta=2.1/8.))
    def reference_solution(self,task):
        _,L=spectrum(task)
        eta=float(task["eta"])
        return {"L":L,"eta":eta,"guaranteed":bool(0<eta<=1/L)}
    def incorrect_submissions(self,task):
        return wrong(self.reference_solution(task))
    def check(self,submission,task):
        H,x,eta=task["H"],task["x0"],float(task["eta"])
        _,L=spectrum(task)
        g=H@x
        delta=-eta*g
        actual=float(.5*(x+delta)@H@(x+delta))
        old=float(.5*x@H@x)
        identity=old-eta*g@g+.5*eta**2*g@H@g
        guaranteed = 0 < eta <= 1 / L
        grad2 = float(g @ g)
        bound = old - 0.5 * eta * grad2
        smooth_bound = old - eta * (1 - 0.5 * L * eta) * grad2
        tol = 1e-9 + 1e-12 * max(abs(old), abs(actual), abs(smooth_bound))
        inv = [
            ("quadratic-identity", numeric_close(actual, identity), "exact Taylor expansion"),
            ("descent-bound", actual <= (bound if guaranteed else smooth_bound) + tol,
             "use the general smoothness bound outside the sufficient range"),
            ("monotone-or-counterexample", not guaranteed or actual <= old + tol,
             "outside the guarantee either increase or decrease is possible"),
        ]
        return checked(submission,self.reference_solution(task),inv,task["case"])


register_problem(P04DescentInequality())
