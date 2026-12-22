"""P03: global spectral instability vs. trajectories without unstable-mode excitation."""
import numpy as np
from math_of_computing.core import ProblemMetadata
from math_of_computing.problems.registry import register_problem
from ._package_a_common import task_for, edge, spectrum, checked, wrong, numeric_close, submitted_scalar, submitted_flag

# GD steps the checker replays to confirm divergence, boundary oscillation or no excitation.
REPLAY_STEPS=20


class P03GDStability:
    metadata=ProblemMetadata("P03","A","anchor","verified","Spectral GD stability boundary", "Independent",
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
        H,x0,eta=task["H"],task["x0"],float(task["eta"])
        lam,vectors=np.linalg.eigh(H)
        L,top=float(lam[-1]),vectors[:,-1]
        multiplier=1.-eta*L
        # Replay plain GD here, independently of the registered gd adapter.
        x=x0.copy()
        top_coordinates=[float(top@x)]
        for _ in range(REPLAY_STEPS):
            x=x-eta*(H@x)
            top_coordinates.append(float(top@x))
        c0,c_last=top_coordinates[0],top_coordinates[-1]
        predicted=c0*multiplier**np.arange(REPLAY_STEPS+1)
        excited_actual=bool(abs(c0)>1e-12)

        eta_critical=submitted_scalar(submission,"eta_critical")
        radius=submitted_scalar(submission,"spectral_radius")
        excited=submitted_flag(submission,"unstable_mode_excited")
        label=submission.get("classification") if isinstance(submission,dict) else None

        threshold_ok=(eta_critical is not None and eta_critical>0
                      and numeric_close(1.-eta_critical*L,-1.)
                      and label==_label_from_threshold(eta,eta_critical))
        excited_ok=(excited is not None and excited==excited_actual
                    and numeric_close(top_coordinates,predicted,atol=1e-10*max(1.,abs(c0))))
        replay_ok=(radius is not None
                   and numeric_close(radius,float(np.max(np.abs(1.-eta*lam))))
                   and _replay_agrees(label,excited,c0,c_last))
        inv=[("spectral-threshold",threshold_ok,"top multiplier is -1 at the submitted threshold; submitted label matches the sign of eta - eta_critical"),
             ("excited-mode",excited_ok,f"replayed top-mode coordinate follows (1-eta*L)^k c0 for {REPLAY_STEPS} steps; submitted flag matches c0 != 0"),
             ("boundary-vs-trajectory",replay_ok,f"submitted radius is max|1-eta*lambda_i|; the {REPLAY_STEPS}-step replay grows, holds or stays unexcited as claimed")]
        return checked(submission,self.reference_solution(task),inv,task["case"])



def _label_from_threshold(eta,eta_critical):
    """Classify a step against a threshold with the reference's 1e-12 boundary band."""
    if eta>eta_critical*(1.+1e-12):
        return "unstable"
    if abs(eta-eta_critical)<=1e-12*eta_critical:
        return "boundary"
    return "contractive"


def _replay_agrees(label,excited,c0,c_last):
    """Whether the replayed top-mode coordinate behaves as the submitted label claims."""
    if excited is False:
        return abs(c_last)<=1e-12
    if excited is not True:
        return False
    if label=="unstable":
        return abs(c_last)>abs(c0)
    if label=="boundary":
        return numeric_close(abs(c_last),abs(c0))
    if label=="contractive":
        return abs(c_last)<abs(c0)
    return False


register_problem(P03GDStability())
