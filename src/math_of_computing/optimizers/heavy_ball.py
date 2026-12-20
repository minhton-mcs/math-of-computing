"""Polyak heavy-ball, v_t = beta*v_(t-1)-eta*g(x_t)."""
import numpy as np
from math_of_computing.core import StepResult, validated_vector
from math_of_computing.optimizers.registry import register_optimizer


class HeavyBall:
    name = "heavy-ball"

    def __init__(self, eta: float = 0.01, beta: float = 0.9):
        self.eta, self.beta = float(eta), float(beta)
        if not np.isfinite(self.eta) or self.eta <= 0 or not np.isfinite(self.beta) or not 0 <= self.beta < 1:
            raise ValueError("require eta>0 and 0<=beta<1")

    def initialize(self, params):
        x = validated_vector(params)
        return {"velocity": np.zeros_like(x), "step": 0}

    def step(self, params, state, gradient_fn, context, action=None):
        x = validated_vector(params)
        eta = float((action or {}).get("eta", self.eta))
        beta = float((action or {}).get("beta", self.beta))
        if set(action or {}) - {"eta", "beta"} or not np.isfinite(eta) or eta <= 0 or not np.isfinite(beta) or not 0 <= beta < 1:
            raise ValueError("invalid heavy-ball parameters")
        v = validated_vector(state["velocity"], name="velocity")
        g = validated_vector(gradient_fn(x.copy(), context.data), name="gradient")
        if x.shape != v.shape or x.shape != g.shape:
            raise ValueError("velocity/gradient shape mismatch")
        new_v = validated_vector(beta * v - eta * g, name="velocity")
        return StepResult(validated_vector(x + new_v), {"velocity": new_v.copy(), "step": int(state.get("step", 0)) + 1},
                          {"eta": eta, "beta": beta, "velocity_norm": float(np.linalg.norm(new_v))})


register_optimizer(HeavyBall())
