"""Central finite differences with an explicit near-zero convention."""

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from math_of_computing.core import FloatArray, validated_vector


@dataclass(frozen=True)
class GradientError:
    passed: bool
    absolute_error: float
    relative_error: float | None
    scale: float


def central_difference(
    loss_fn: Callable[[FloatArray, Any], float],
    params: FloatArray,
    context: Any = None,
    step_size: float = 1e-5,
) -> FloatArray:
    params = validated_vector(params)
    if not np.isfinite(step_size) or step_size <= 0:
        raise ValueError("step_size must be finite and positive")
    numeric = np.empty_like(params)
    for index in range(params.size):
        delta = np.zeros_like(params)
        delta[index] = step_size
        plus = float(loss_fn(params + delta, context))
        minus = float(loss_fn(params - delta, context))
        if not np.isfinite(plus) or not np.isfinite(minus):
            raise ValueError("loss must remain finite during finite differences")
        numeric[index] = (plus - minus) / (2.0 * step_size)
    return numeric


def check_gradient(
    loss_fn: Callable[[FloatArray, Any], float],
    grad_fn: Callable[[FloatArray, Any], FloatArray],
    params: FloatArray,
    context: Any = None,
    step_size: float = 1e-5,
) -> GradientError:
    params = validated_vector(params)
    analytic = validated_vector(grad_fn(params.copy(), context), name="analytic gradient")
    if analytic.shape != params.shape:
        raise ValueError("analytic gradient shape must match params")
    numeric = central_difference(loss_fn, params, context, step_size)
    absolute = float(np.linalg.norm(analytic - numeric))
    scale = max(float(np.linalg.norm(analytic)), float(np.linalg.norm(numeric)))
    if scale < 1e-8:
        return GradientError(absolute < 1e-10, absolute, None, scale)
    relative = absolute / scale
    return GradientError(relative < 1e-6, absolute, relative, scale)
