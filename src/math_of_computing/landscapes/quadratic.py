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


class StochasticQuadratic(QuadraticLandscape):
    """Unregistered P19 wrapper (WP E): quadratic plus additive minibatch gradient noise.

    The per-step context is a noise vector ``xi`` frozen for the whole step.
    The sampled loss is ``f(x) + xi^T x``, so ``grad = H x - b + xi``. A context
    of ``None`` gives the deterministic quadratic. ``noise_model="gaussian"``
    draws ``xi`` as the mean of ``batch_size`` independent ``N(0, C)`` samples,
    so ``Cov[xi] = C / B``. ``noise_model="cauchy"`` draws each coordinate as
    the mean of ``batch_size`` independent ``Cauchy(0, noise_scale_i)`` samples;
    this mean is again ``Cauchy(0, noise_scale_i)`` and has no finite variance,
    so ``noise_cov`` is ignored for that model.
    """

    name = "stochastic-quadratic"

    def __init__(self, H=None, b=None, noise_cov=None, batch_size=1, noise_model="gaussian",
                 noise_scale=None):
        super().__init__(H, b)
        n = self.H.shape[0]
        C = np.eye(n) if noise_cov is None else np.asarray(noise_cov, dtype=np.float64)
        if C.shape != (n, n) or not np.all(np.isfinite(C)) or not np.allclose(C, C.T, rtol=0, atol=1e-12):
            raise ValueError("noise_cov must be a finite symmetric matrix matching H")
        if np.min(np.linalg.eigvalsh(C)) < -1e-12:
            raise ValueError("noise_cov must be positive semidefinite")
        if isinstance(batch_size, bool) or int(batch_size) != batch_size or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if noise_model not in ("gaussian", "cauchy"):
            raise ValueError("noise_model must be 'gaussian' or 'cauchy'")
        scale = np.ones(n) if noise_scale is None else np.asarray(noise_scale, dtype=np.float64)
        if scale.shape != (n,) or not np.all(np.isfinite(scale)) or np.any(scale <= 0):
            raise ValueError("noise_scale must be a finite positive vector matching H")
        self.noise_cov = C
        self.noise_scale = scale
        self.batch_size = int(batch_size)
        self.noise_model = noise_model

    def _noise(self, context):
        n = self.H.shape[0]
        if context is None:
            return np.zeros(n, dtype=np.float64)
        xi = validated_vector(np.asarray(context, dtype=np.float64), name="noise context")
        if xi.shape != (n,):
            raise ValueError("noise context dimension mismatch")
        return xi

    def loss(self, params, context=None):
        return float(super().loss(params) + self._noise(context) @ validated_vector(params))

    def grad(self, params, context=None):
        return validated_vector(super().grad(params) + self._noise(context))

    def sample_noise(self, rng, step=None):
        """Context factory for ``OptimizationEnvironment``: one frozen minibatch noise draw."""
        n, B = self.H.shape[0], self.batch_size
        if self.noise_model == "cauchy":
            return (rng.standard_cauchy(size=(B, n)) * self.noise_scale).mean(axis=0)
        return rng.multivariate_normal(np.zeros(n), self.noise_cov, size=B, method="eigh").mean(axis=0)

    def gradient_check_cases(self):
        n = self.H.shape[0]
        noise = np.linspace(-0.5, 0.5, n)
        return (GradientCheckCase("stochastic-quadratic-noise-free", self.initialize(0)),
                GradientCheckCase("stochastic-quadratic-frozen-noise", self.initialize(3), noise))
