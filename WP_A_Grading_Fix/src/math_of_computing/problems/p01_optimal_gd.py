"""P01: exact minimax gradient-descent step and degenerate-case classification."""
import numpy as np
from math_of_computing.core import ProblemMetadata
from math_of_computing.problems.registry import register_problem
from ._package_a_common import task_for, edge, spectrum, gd_params, checked, wrong, numeric_close


class P01OptimalGD:
    metadata = ProblemMetadata("P01", "A", "anchor", "implemented", "Optimal GD step and contraction rate", "Independent",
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
            _, eigenvectors = np.linalg.eigh(task["H"])
            null_mode = eigenvectors[:, 0]
            gradient = task["H"] @ null_mode
            next_mode = null_mode - gradient
            inv = [
                ("minimax-eigenmodes", numeric_close(gradient, np.zeros_like(null_mode)),
                 "the zero eigenvalue prevents uniform contraction for any step"),
                ("one-step-contraction", numeric_close(next_mode, null_mode),
                 "a unit GD step leaves the unit null mode fixed"),
            ]
        else:
            raw = submission.get("eta_star") if isinstance(submission, dict) else None
            try:
                eta = float(raw) if np.isscalar(raw) else np.nan
            except (ValueError, TypeError, OverflowError):
                eta = np.nan
            stable = bool(np.isfinite(eta) and 0 < eta < 2 / L)
            rho = ans["rho_star"]
            x = task["x0"]
            radius = observed = np.nan
            if np.isfinite(eta) and abs(eta) <= 4 / L:
                radius = np.max(np.abs(1 - eta * np.linalg.eigvalsh(task["H"])))
                observed = np.linalg.norm(x - eta * (task["H"] @ x))
            inv = [
                ("stable-step", stable, "require 0 < submitted eta < 2/L"),
                ("minimax-eigenmodes", stable and numeric_close(eta * (mu + L), 2.),
                 "submitted step balances the endpoint modes"),
                ("one-step-contraction", numeric_close(observed, rho * np.linalg.norm(x)),
                 "check the submitted GD update on the two endpoint modes"),
                ("spectral-radius", numeric_close(radius, rho), "submitted operator radius"),
            ]
        return checked(submission,ans,inv,task["case"])


register_problem(P01OptimalGD())
