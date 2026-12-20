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
        projected=task["x0"]
        high_excited=bool(abs(projected[-1])>1e-12)
        label="unstable" if rho>1+1e-12 else "boundary" if abs(rho-1)<=1e-12 else "contractive"
        return {"eta_critical":2./L,"spectral_radius":rho,"classification":label,"unstable_mode_excited":high_excited}
    def incorrect_submissions(self,task):
        return wrong(self.reference_solution(task))
    def check(self,submission,task):
        _,L=spectrum(task)
        eta=float(task["eta"])
        mode=1.-eta*L
        x=task["x0"]
        inv=[("spectral-threshold",numeric_close(mode,1.-eta*L),"high-frequency factor is 1-eta*L"),
             ("excited-mode",numeric_close((x-eta*task["H"]@x)[-1],mode*x[-1]),"unstable projection follows scalar recurrence"),
             ("boundary-vs-trajectory",bool(abs(mode)>1 or abs(mode+1)<1e-12),"test includes global unstable or neutral edge even if trajectory unexcited")]
        return checked(submission,self.reference_solution(task),inv,task["case"])


register_problem(P03GDStability())
