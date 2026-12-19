"""P05 proposal: Nesterov acceleration spectral-rate certification (pending team approval)."""
import numpy as np
from math_of_computing.core import ProblemMetadata
from math_of_computing.problems.registry import register_problem
from ._package_a_common import task_for, edge, spectrum, nest_params, mode_radius, checked, wrong, numeric_close


class P05Nesterov:
    metadata=ProblemMetadata("P05","A","extension","implemented","Nesterov look-ahead acceleration on quadratics", "Independent",
                             ("nesterov",), ("quadratic",),"Nesterov, Introductory Lectures on Convex Optimization (2004), §2.2", ("lookahead-recurrence","spectral-rate"))
    def generate(self,seed):
        return task_for("P05",seed)
    def adversarial_cases(self):
        return (edge("P05","kappa-one","degenerate","zero momentum and one-step convergence",[4.,4.],[1.,1.]),
                edge("P05","kappa-million","ill-conditioned","slow but certified acceleration",[1.,1e6],[1.,1.]))
    def reference_solution(self,task):
        mu,L=spectrum(task)
        eta,beta,rho=nest_params(mu,L)
        return {"eta":eta,"beta":beta,"spectral_radius":rho}
    def incorrect_submissions(self,task):
        return wrong(self.reference_solution(task))
    def check(self,submission,task):
        mu,L=spectrum(task)
        eta,beta,rho=nest_params(mu,L)
        radii=[mode_radius(l,eta,beta,True) for l in (mu,L)]
        inv=[("lookahead-recurrence",numeric_close(1-eta*L,0.0),"gradient evaluated at extrapolated point"),
             ("spectral-rate",numeric_close(max(radii),rho,rtol=1e-6,atol=1e-7),"root radius equals 1-sqrt(mu/L)"),
             ("improvement-over-gd",bool(rho<(L-mu)/(L+mu)) if L>mu else bool(rho==0),"strict spectral-rate improvement for kappa>1")]
        return checked(submission,self.reference_solution(task),inv,task["case"])


register_problem(P05Nesterov())
