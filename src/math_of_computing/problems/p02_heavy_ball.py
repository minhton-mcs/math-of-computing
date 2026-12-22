"""P02: Polyak heavy-ball spectral rate on strongly convex quadratics."""
import numpy as np
from math_of_computing.core import ProblemMetadata
from math_of_computing.problems.registry import register_problem
from ._package_a_common import task_for, edge, spectrum, hb_params, mode_radius, checked, wrong, numeric_close, submitted_scalar


class P02HeavyBall:
    metadata=ProblemMetadata("P02","A","anchor","verified","Polyak heavy-ball parameters and asymptotic rate", "Independent",
                             ("heavy-ball",), ("quadratic",), "Polyak 1964; Nocedal & Wright Numerical Optimization §5.2", ("polyak-parameters","characteristic-roots"))
    def generate(self, seed):
        return task_for("P02", seed)
    def adversarial_cases(self):
        return (edge("P02", "kappa-one", "degenerate", "equal curvature yields exact one-step solution",[3.,3.],[1.,1.]),
                edge("P02", "kappa-million", "ill-conditioned", "check radius from roots, not slope",[1.,1e6],[1.,1.]))
    def reference_solution(self, task):
        mu,L=spectrum(task)
        eta,beta,rho=hb_params(mu,L)
        return {"eta_star":eta,"beta_star":beta,"rho_asymptotic":rho}
    def incorrect_submissions(self,task):
        return wrong(self.reference_solution(task))
    def check(self, submission, task):
        mu,L=spectrum(task)
        # Each identity is evaluated with the submitted (eta, beta, rho), not the reference.
        eta=submitted_scalar(submission,"eta_star")
        beta=submitted_scalar(submission,"beta_star")
        rho=submitted_scalar(submission,"rho_asymptotic")
        if eta is None or beta is None or rho is None or beta<0:
            reason="submitted eta_star, beta_star >= 0 and rho_asymptotic must be finite numbers"
            inv=[(name,False,reason) for name in ("polyak-parameters","characteristic-roots","accelerated-rate")]
        else:
            root=np.sqrt(beta)
            radii=[mode_radius(lam,eta,beta) for lam in (mu,L)]
            inv=[("polyak-parameters",numeric_close(1.+beta-eta*mu,2.*root) and numeric_close(1.+beta-eta*L,-2.*root) and numeric_close(beta,rho**2),
                  "endpoint matching 1+beta-eta*mu = 2*sqrt(beta), 1+beta-eta*L = -2*sqrt(beta), and beta = rho^2"),
                 ("characteristic-roots",all(numeric_close(t,rho,rtol=1e-6,atol=1e-7) for t in radii),"with the submitted eta and beta, both endpoint characteristic roots have modulus rho"),
                 ("accelerated-rate",bool(0.<=rho<(L-mu)/(L+mu)) if L>mu else numeric_close(rho,0.),"submitted asymptotic rate beats the optimal GD factor (kappa-1)/(kappa+1)")]
        return checked(submission,self.reference_solution(task),inv,task["case"])


register_problem(P02HeavyBall())
