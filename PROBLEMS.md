# Problem registry

The [project specification](docs/PROJECT_SPEC.md#current-scope) requires the eight anchors below. Each statement includes the assumptions, submission format, reference answer, tolerance, invariants, adversarial cases, and worked solution. The [Python problem package](src/math_of_computing/problems/) supplies the generators and checkers.

## Required anchors

All eight anchors are registered as `verified`.

| ID | Problem | Package | Dependency | Optimizer(s) | Setting |
| --- | --- | --- | --- | --- | --- |
| P01 | [Optimal GD step and contraction](docs/problems/P01.md) | A | Independent | GD | Quadratic |
| P02 | [Optimal heavy-ball parameters and rate](docs/problems/P02.md) | A | Independent | Heavy-ball | Quadratic |
| P03 | [GD divergence threshold and mode excitation](docs/problems/P03.md) | A | Independent | GD | Quadratic |
| P04 | [Smoothness descent bound](docs/problems/P04.md) | A | Independent | GD | Quadratic |
| P06 | [Adam first-moment bias correction](docs/problems/P06.md) | B | Independent | Adam | Gradient sequence with a common mean |
| P11 | [Adam non-convergence and the AMSGrad remedy](docs/problems/P11.md) | C | WP B’s Adam | Adam, AMSGrad | Reddi online problem |
| P17 | [Edge of stability](docs/problems/P17.md) | D | WP A’s GD | GD, RMSProp | Small MLP |
| P19 | [SGD stationary covariance](docs/problems/P19.md) | E | WP A’s quadratic | SGD | Stochastic quadratic |

## Registered extensions

These optional checkers have `implemented` status. Run them together with the anchors using `uv run math-check --all` or select one using `uv run math-check --problem PXX`.

| ID | Package | Checker |
| --- | --- | --- |
| P05 | A | [Nesterov look-ahead acceleration](src/math_of_computing/problems/p05_nesterov.py) |
| P10 | C | [AMSGrad effective learning-rate monotonicity](src/math_of_computing/problems/p10_amsgrad_monotonicity.py) |
| P12 | C | [AMSGrad regret and momentum bounds](src/math_of_computing/problems/p12_amsgrad_regret.py) |
| P13 | C | [Weighted projection onto a box or ball](src/math_of_computing/problems/p13_weighted_projection.py) |

See the [checker commands](README.md#check-the-problems), [problem template](docs/PROBLEM_TEMPLATE.md), and [completion gate](AGENTS.md#problem-completion-gate).
