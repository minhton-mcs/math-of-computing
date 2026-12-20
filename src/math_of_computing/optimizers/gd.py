"""Fixed-step full-batch gradient descent; authored for Package A."""
import numpy as np
from math_of_computing.core import StepResult, validated_vector
from math_of_computing.optimizers.registry import register_optimizer


class GradientDescent:
    name = "gd"

    def __init__(self, eta: float = 0.01):
        self.eta = float(eta)
        if not np.isfinite(self.eta) or self.eta <= 0:
            raise ValueError("eta must be positive and finite")

    def initialize(self, params):
        validated_vector(params)
        return {"step": 0}

    def step(self, params, state, gradient_fn, context, action=None):
        x = validated_vector(params)
        eta = float((action or {}).get("eta", self.eta))
        if not np.isfinite(eta) or eta <= 0:
            raise ValueError("eta must be finite and positive")
        if set(action or {}) - {"eta"}:
            raise ValueError("unsupported GD action")
        g = validated_vector(gradient_fn(x.copy(), context.data), name="gradient")
        if g.shape != x.shape:
            raise ValueError("gradient shape differs from params")
        y = validated_vector(x - eta * g)
        return StepResult(y, {"step": int(state.get("step", 0)) + 1},
                          {"eta": eta, "gradient_norm": float(np.linalg.norm(g))})


register_optimizer(GradientDescent())
