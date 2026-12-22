"""Independent finite-dimensional exact references/checks for owner A (not registered)."""
from __future__ import annotations
import time
import numpy as np
from math_of_computing.core import AdversarialCase, CheckResult, InvariantResult


def task_for(pid, seed):
    rng = np.random.default_rng(int(seed))
    mu = float(rng.uniform(0.5, 2.0))
    kappa = float(rng.uniform(2.0, 90.0))
    L = mu*kappa
    x = rng.uniform(0.5, 1.5, size=2).astype(np.float64)
    return {"id": pid, "H": np.diag([mu, L]), "x0": x, "seed": int(seed), "case": "regular"}


def edge(pid, code, category, rationale, H, x0, **kwargs):
    task = {"id": pid, "H": np.diag(np.asarray(H, dtype=np.float64)),
            "x0": np.asarray(x0, dtype=np.float64), "case": code}
    task.update(kwargs)
    return AdversarialCase(code, category, task, rationale)


def spectrum(task):
    ev = np.linalg.eigvalsh(task["H"])
    return float(ev[0]), float(ev[-1])


def gd_params(mu, L):
    return 2.0/(mu + L), (L-mu)/(L+mu)


def hb_params(mu, L):
    a,b=np.sqrt(L),np.sqrt(mu)
    rho=(a-b)/(a+b)
    return 4.0/(a+b)**2, rho**2, rho


def nest_params(mu, L):
    r=np.sqrt(mu/L)
    return 1./L, (1.-r)/(1.+r), 1.-r


def numeric_close(got, want, rtol=1e-8, atol=1e-10):
    try:
        if isinstance(want, str) or want is None or isinstance(want, bool):
            return type(got) is type(want) and got == want
        # Only real numbers (or arrays of them) count: text such as "10" and bools are malformed.
        a = np.asarray(got)
        if a.dtype.kind not in "iuf":
            return False
        a = a.astype(np.float64)
        b = np.asarray(want, dtype=np.float64)
        return a.shape == b.shape and bool(np.all(np.isfinite(a))) and bool(np.allclose(a, b, rtol=rtol, atol=atol))
    except (TypeError, ValueError, OverflowError):
        return False


def submitted_scalar(submission, key):
    """Return a submitted finite real number as float, or None if missing or malformed."""
    if not isinstance(submission, dict):
        return None
    value = submission.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def submitted_flag(submission, key):
    """Return a submitted bool, or None if missing or not a bool."""
    if not isinstance(submission, dict):
        return None
    value = submission.get(key)
    return value if isinstance(value, bool) else None


def checked(submission, expected, invariants, case_id):
    """Return a graded CheckResult and never throw for malformed candidate answers."""
    t0=time.perf_counter()
    if not isinstance(submission, dict):
        submission={}
    checks = {}
    for key, answer in expected.items():
        got = submission.get(key, "__missing__")
        ok = numeric_close(got, answer)
        checks["answer-"+key] = InvariantResult(ok, expected=answer, actual=(got if isinstance(got,(str,int,float,bool,type(None))) else "invalid"),
                                                 tolerance=1e-8, message="independent closed-form reference")
    for name, yes, msg in invariants:
        checks[name] = InvariantResult(bool(yes), message=msg)
    score = sum(v.passed for v in checks.values())/len(checks)
    return CheckResult(bool(all(v.passed for v in checks.values())), float(score), checks,
                       case_id=case_id, runtime_seconds=time.perf_counter()-t0)


def wrong(reference):
    candidate=dict(reference)
    for k,v in candidate.items():
        if isinstance(v,(float,int)) and not isinstance(v,bool):
            candidate[k]=float(v)+0.1*max(1.,abs(float(v)))
            return (candidate, {})
    key=next(iter(candidate))
    candidate[key]="wrong"
    return (candidate, {})


def mode_radius(lam, eta, beta, nesterov=False):
    """Eigenvalues of the scalar 2-step recurrence; independent of iterative optimizer."""
    q=1.-eta*lam
    a=q*(1.+beta) if nesterov else 1.-eta*lam+beta
    b=q*beta if nesterov else beta
    return float(max(abs(np.roots([1.,-a,b]))))
