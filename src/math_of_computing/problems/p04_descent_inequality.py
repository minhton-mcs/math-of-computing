"""P04: L-smooth descent lemma; outside 0 < eta <= 1/L only the general smoothness bound applies."""
import numpy as np
from math_of_computing.core import ProblemMetadata
from math_of_computing.problems.registry import register_problem
from ._package_a_common import task_for, edge, spectrum, checked, wrong, numeric_close, submitted_flag


class P04DescentInequality:
    metadata=ProblemMetadata("P04","A","anchor","verified","GD monotone decrease from L-smoothness", "Independent",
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
        grad2=float(g@g)
        bound=old-.5*eta*grad2
        # Descent lemma with the GD step, valid for every eta: f(x_next) <= f(x) - eta(1 - L eta/2)||g||^2.
        smooth_bound=old-eta*(1.-.5*L*eta)*grad2
        tol=1e-9+1e-12*max(abs(old),abs(actual),abs(smooth_bound))
        # The inequalities follow the submitted flag. A false flag claims only that the premise
        # 0 < eta <= 1/L fails; it never implies an increase (any 1/L < eta < 2/L still decreases).
        guaranteed=submitted_flag(submission,"guaranteed")
        if guaranteed is None:
            descent=monotone=False
        elif guaranteed:
            descent=bool(0<eta<=1/L and actual<=bound+tol)
            monotone=bool(actual<=old+tol)
        else:
            descent=bool(not 0<eta<=1/L and actual<=smooth_bound+tol)
            monotone=bool(eta>2/L or actual<=old+tol)
        inv=[("quadratic-identity",numeric_close(actual,identity),"second order Taylor formula exact"),
             ("descent-bound",descent,"if guaranteed: 0<eta<=1/L and f(x-eta g) <= f(x)-(eta/2)||g||^2; if not: eta>1/L and only the general bound f(x)-eta(1-L eta/2)||g||^2 holds"),
             ("monotone-or-counterexample",monotone,"loss does not increase when guaranteed or when eta<=2/L; beyond 2/L no direction is claimed")]
        return checked(submission,self.reference_solution(task),inv,task["case"])


register_problem(P04DescentInequality())
