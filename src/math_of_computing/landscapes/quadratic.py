"""Seeded convex quadratic landscape with analytic gradient and HVP."""
import numpy as np
from math_of_computing.core import GradientCheckCase, validated_vector
from math_of_computing.landscapes.registry import register_landscape


class QuadraticLandscape:
    name = "quadratic"

    def __init__(self, H=None, b=None):
        self.H = np.diag([1., 4., 16.]) if H is None else np.asarray(H, dtype=np.float64)
        if self.H.ndim != 2 or self.H.shape[0] != self.H.shape[1] or not np.all(np.isfinite(self.H)) or not np.allclose(self.H, self.H.T, rtol=0, atol=1e-12):
            raise ValueError("H must be finite symmetric square matrix")
        if np.min(np.linalg.eigvalsh(self.H)) < -1e-12:
            raise ValueError("H must be positive semidefinite")
        n = len(self.H)
        self.b = np.zeros(n, dtype=np.float64) if b is None else validated_vector(np.asarray(b, dtype=np.float64))
        if self.b.shape != (n,):
            raise ValueError("b shape mismatch")

    def initialize(self, seed):
        return np.random.default_rng(int(seed)).normal(size=len(self.H)).astype(np.float64)

    def loss(self, params, context=None):
        x = validated_vector(params)
        if x.size != self.H.shape[0]:
            raise ValueError("parameter dimension mismatch")
        return float(0.5*x @ self.H @ x - self.b @ x)

    def grad(self, params, context=None):
        x = validated_vector(params)
        if x.size != self.H.shape[0]:
            raise ValueError("parameter dimension mismatch")
        return validated_vector(self.H @ x - self.b)

    def hvp(self, params, vector, context=None):
        x, v = validated_vector(params), validated_vector(vector, name="vector")
        if x.shape != v.shape or x.size != self.H.shape[0]:
            raise ValueError("HVP dimension mismatch")
        return validated_vector(self.H @ v)

    def gradient_check_cases(self):
        return (GradientCheckCase("quadratic-seed-0", self.initialize(0)),
                GradientCheckCase("quadratic-seed-7", self.initialize(7)))


register_landscape(QuadraticLandscape())
