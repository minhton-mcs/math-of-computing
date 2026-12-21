"""P03: global spectral instability vs. trajectories without unstable-mode excitation."""
import numpy as np
from math_of_computing.core import ProblemMetadata
from math_of_computing.problems.registry import register_problem
from ._package_a_common import task_for, edge, spectrum, checked, wrong, numeric_close


class P03GDStability:
    metadata=ProblemMetadata("P03","A","anchor","implemented","Spectral GD stability boundary", "Independent",
                             ("gd",), ("quadratic",),"Boyd & Vandenberghe, Convex Optimization §9.3", ("spectral-threshold","excited-mode"))
    def generate(self,seed):
        task=task_for("P03",seed)
        _,L=spectrum(task)
        task["eta"]=2.12/L
        return task
    def adversarial_cases(self):
        return (edge("P03","exact-boundary","reasoning-breaking","eta=2/L oscillates rather than contracts",[1.,10.],[0.,1.],eta=0.2),
                edge("P03","unexcited-unstable","reasoning-breaking","unstable eigendirection not excited",[1.,10.],[1.,0.],eta=0.22))
    def reference_solution(self,task):
        _,L=spectrum(task)
        eta=float(task["eta"])
        rho=float(np.max(np.abs(1.-eta*np.linalg.eigvalsh(task["H"]))))
        _, basis = np.linalg.eigh(task["H"])
        projected = basis.T @ task["x0"]
        high_excited=bool(abs(projected[-1])>1e-12)
        label="unstable" if rho>1+1e-12 else "boundary" if abs(rho-1)<=1e-12 else "contractive"
        return {"eta_critical":2./L,"spectral_radius":rho,"classification":label,"unstable_mode_excited":high_excited}
    def incorrect_submissions(self,task):
        return wrong(self.reference_solution(task))
    def check(self,submission,task):
        H, x = task["H"], task["x0"]
        eta = float(task["eta"])
        values, basis = np.linalg.eigh(H)
        factors = 1 - eta * values
        projected = basis.T @ x
        updated = basis.T @ (x - eta * (H @ x))
        answer = self.reference_solution(task)
        radius = answer["spectral_radius"]
        operator = np.eye(len(x)) - eta * H
        inv = [
            ("spectral-threshold", numeric_close(np.linalg.norm(operator, 2), radius),
             "operator norm matches the maximum absolute eigenvalue"),
            ("excited-mode", numeric_close(updated, factors * projected),
             "each excited eigenmode follows its scalar recurrence"),
            ("trajectory-bound", np.linalg.norm(updated) <= radius * np.linalg.norm(x) + 1e-10,
             "the spectral radius bounds growth even for an unexcited top mode"),
        ]
        return checked(submission,answer,inv,task["case"])


register_problem(P03GDStability())
