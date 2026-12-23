# Verification

Shared checks used by every work package:

- `check_gradient` independently compares a handwritten gradient with float64 central differences.
- `math-check` runs a registered problem's generated and adversarial cases, then writes JSON evidence.

## Landscape use

Return representative `GradientCheckCase` values from `gradient_check_cases()`. The project contract automatically checks every registered landscape. During development, run a case directly:

```python
from math_of_computing.verification import check_gradient

error = check_gradient(landscape.loss, landscape.grad, params, context)
assert error.passed, error
```

Then run:

```bash
uv run pytest tests/contracts/test_numerical_and_dependency_rules.py
```

## Problem use

Implement and register the problem through `src/math_of_computing/problems/`; do not import the runner into the problem. Once registered, run:

```bash
uv run math-check --problem PXX --output results/PXX.json
```

The command calls `generate`, `reference_solution`, `adversarial_cases`, and `check` automatically. Use `math-check --output results/checker_results.json` for the final R8 evidence. The default run includes only the eight required anchors, and `--all` adds the registered extensions. The run passes when all eight anchors are registered and every case passes within the time limit. For submission, also check that `summary.unverified_anchors` is empty. [Result format](../../../docs/INTERFACES.md#registries-and-results)
