"""P01: exact minimax gradient-descent step and degenerate-case classification."""
import numpy as np
from math_of_computing.core import ProblemMetadata
from math_of_computing.problems.registry import register_problem
from ._package_a_common import task_for, edge, spectrum, gd_params, checked, wrong, numeric_close, submitted_scalar, submitted_flag


class P01OptimalGD:
    metadata = ProblemMetadata("P01", "A", "anchor", "verified", "Optimal GD step and contraction rate", "Independent",
                               ("gd",), ("quadratic",), "Boyd & Vandenberghe, Convex Optimization §9.3", ("minimax-eigenmodes", "one-step-contraction"))

    def generate(self, seed):
        return task_for("P01", seed)

    def adversarial_cases(self):
        return (
            edge("P01", "pdf-kappa-million", "ill-conditioned", "Required lecturer case: exact rate without long trajectory", [1., 1e6], [2**-0.5,2**-0.5]),
            edge("P01", "pdf-mu-zero", "reasoning-breaking", "Required lecturer case: no strong-convexity guarantee", [0.,1.], [1.,1.]),
        )

    def reference_solution(self, task):
        mu,L=spectrum(task)
        if mu == 0:
            return {"applicable": False,"eta_star":None,"rho_star":None,"kappa":None,"classification":"not-strongly-convex"}
        eta,rho=gd_params(mu,L)
        return {"applicable":True,"eta_star":eta,"rho_star":rho,"kappa":L/mu,"classification":"strongly-convex"}

    def incorrect_submissions(self, task):
        return wrong(self.reference_solution(task))

    def check(self, submission, task):
        mu,L=spectrum(task)
        ans=self.reference_solution(task)
        if mu == 0:
            # The zero mode has multiplier 1 for every step, so no step contracts uniformly.
            # Each check pairs that task fact with what the submission claims about it.
            _, eigenvectors = np.linalg.eigh(task["H"])
            null_mode = eigenvectors[:, 0]
            gradient = task["H"] @ null_mode
            next_mode = null_mode - gradient
            sub = submission if isinstance(submission, dict) else {}
            def reported_none(key):
                return key in sub and sub[key] is None
            inv = [
                ("minimax-eigenmodes",
                 numeric_close(gradient, np.zeros_like(null_mode)) and submitted_flag(sub, "applicable") is False
                 and reported_none("eta_star") and reported_none("kappa"),
                 "H has a zero mode, so no step balances the endpoints below 1: submission must report applicable=False and no eta_star or kappa"),
                ("one-step-contraction",
                 numeric_close(next_mode, null_mode) and reported_none("rho_star")
                 and sub.get("classification") == "not-strongly-convex",
                 "a GD step leaves the unit null mode fixed, so no contraction rate exists: submission must report rho_star=None and not-strongly-convex"),
            ]
        else:
            # Each identity is evaluated with the submitted step and rate, not the reference.
            # stable-step comes from Loc's WP A grading fix (temp/loc-fix).
            eta=submitted_scalar(submission,"eta_star")
            rho=submitted_scalar(submission,"rho_star")
            if eta is None or rho is None:
                reason="submitted eta_star and rho_star must be finite numbers"
                inv=[(name,False,reason) for name in ("stable-step","minimax-eigenmodes","one-step-contraction","spectral-radius")]
            else:
                eig=np.linalg.eigvalsh(task["H"])
                x0=task["x0"]
                observed=np.linalg.norm(x0-eta*task["H"]@x0)/np.linalg.norm(x0)
                inv=[("stable-step",bool(0.<eta<2./L),"submitted step lies in the GD stability range 0 < eta < 2/L"),
                     ("minimax-eigenmodes",numeric_close(1.-eta*mu,-(1.-eta*L)),"submitted step equalizes the endpoint multipliers: 1-eta*mu = -(1-eta*L)"),
                     ("one-step-contraction",numeric_close(observed,rho,rtol=1e-8),"one GD step with the submitted step shrinks ||x0|| by the submitted rate"),
                     ("spectral-radius",numeric_close(max(abs(1.-eta*eig)),rho),"submitted rate is the spectral radius of I - eta*H")]
        return checked(submission,ans,inv,task["case"])


register_problem(P01OptimalGD())
