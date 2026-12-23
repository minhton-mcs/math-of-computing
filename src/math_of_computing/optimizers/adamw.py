"""AdamW applies decoupled decay to the previous parameters."""

from math_of_computing.core import FloatArray
from math_of_computing.optimizers.adam import Adam, _finite_scalar
from math_of_computing.optimizers.registry import register_optimizer


class AdamW(Adam):
    name = "adamw"

    def __init__(
        self,
        *,
        learning_rate: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        super().__init__(learning_rate=learning_rate, beta1=beta1, beta2=beta2, eps=eps)
        self.weight_decay = _finite_scalar(weight_decay, "weight_decay")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative")

    def _update(
        self,
        params: FloatArray,
        gradient: FloatArray,
        buffers: dict[str, FloatArray],
        learning_rate: float,
        step: int,
    ) -> tuple[FloatArray, dict[str, FloatArray]]:
        # We can reuse the Adam updat and then apply the weight decay to the parameters.
        # Keep decay out of both moments and use the step's effective rate.
        updated, moments = super()._update(params, gradient, buffers, learning_rate, step)  # Adam update
        return updated - learning_rate * self.weight_decay * params, moments


register_optimizer(AdamW())
