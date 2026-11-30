"""Tests for the implemented shared scaffold rather than future project adapters."""

import numpy as np
import pytest

from math_of_computing.core import StepContext, validated_vector
from math_of_computing.verification import check_gradient


def test_validated_vector_copies_valid_float64_input() -> None:
    source = np.array([1.0, 2.0], dtype=np.float64)
    result = validated_vector(source)
    result[0] = 99.0
    assert source[0] == 1.0


@pytest.mark.parametrize(
    "value",
    [
        np.array([[1.0]], dtype=np.float64),
        np.array([1.0], dtype=np.float32),
        np.array([np.inf], dtype=np.float64),
    ],
)
def test_validated_vector_rejects_contract_violations(value) -> None:
    with pytest.raises(ValueError):
        validated_vector(value)


def test_step_context_is_one_based() -> None:
    with pytest.raises(ValueError):
        StepContext(step=0)


def test_central_difference_contract_on_known_quadratic() -> None:
    def loss(params, _context):
        return float(0.5 * params @ params)

    def grad(params, _context):
        return params.copy()

    error = check_gradient(loss, grad, np.array([1.0, -2.0], dtype=np.float64))
    assert error.passed
