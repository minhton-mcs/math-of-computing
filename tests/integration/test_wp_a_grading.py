"""Regression tests for WP A grading near and beyond the GD bounds."""
import numpy as np
import pytest

from math_of_computing.problems.p01_optimal_gd import P01OptimalGD
from math_of_computing.problems.p03_gd_stability import P03GDStability
from math_of_computing.problems.p04_descent_inequality import P04DescentInequality


@pytest.mark.parametrize("step", [2e-6, np.nextafter(2e-6, np.inf), 2.00005e-6])
def test_submitted_step(step):
    p = P01OptimalGD()
    task = next(e.task for e in p.adversarial_cases() if e.case_id == "pdf-kappa-million")
    answer = p.reference_solution(task)
    assert p.check(answer, task).passed
    result = p.check(dict(answer, eta_star=step), task)
    assert not result.passed
    assert not result.invariants["minimax-eigenmodes"].passed
    assert not result.invariants["spectral-radius"].passed


@pytest.mark.parametrize("step", [0.05, 0.15])
def test_contractive_step(step):
    p = P03GDStability()
    task = dict(p.generate(0), H=np.diag([1., 10.]), eta=step)
    answer = p.reference_solution(task)
    assert answer["classification"] == "contractive"
    assert p.check(answer, task).passed
    assert not p.check(dict(answer, classification="unstable"), task).passed


@pytest.mark.parametrize("step,x", [(0.15, [0., 1.]), (0.21, [1., 0.]), (0.2, [0., 1.])])
def test_no_guarantee_does_not_imply_increase(step, x):
    p = P04DescentInequality()
    task = dict(p.generate(0), H=np.diag([1., 10.]), x0=np.array(x), eta=step)
    answer = p.reference_solution(task)
    assert answer["guaranteed"] is False
    assert p.check(answer, task).passed
    assert not p.check(dict(answer, guaranteed=True), task).passed
