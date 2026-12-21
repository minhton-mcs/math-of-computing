# Math of Computing

This Optimizer Arena capstone asks when convergence theory predicts observed optimizer behavior. The team is building nine NumPy/SciPy optimizers, five landscapes, reproducible experiments, and eight automatically checked problems.

## Team

| Student ID | Name |
| ---: | --- |
| 21026029 | Tôn Thất Nhật Minh |
| 21026010 | Phạm Việt Hoàng |
| 21026007 | Nguyễn Đức Lộc |
| 21026042 | Nguyễn Thế Quang |
| 21026022 | Lê Vũ Thanh Trúc |

## Setup and checks

Use Python 3.11 or newer.

```bash
uv sync --all-extras
uv run pytest
uv run math-check --output results/checker_results.json
uv run math-experiment --all --seed 0
```

For pip, activate a virtual environment, run `python -m pip install -e ".[dev]"`, and omit `uv run` from the commands.

The full suite includes compliance gates for the optimizer and landscape inventory and all eight anchors. During development, use `uv run pytest -m "not compliance"` to check runnable work. The checker reports incomplete anchors in `summary.missing_verified_anchors`. Use `--problem PXX` with either CLI to run one registered entry.

Run `uv run pytest tests/unit/test_environment.py tests/integration/test_p17_experiment.py` to check the registered GD adapter with frozen Rosenbrock noise and the deterministic P17 MLP.

To check P11 and log an Adam versus AMSGrad experiment, run

```bash
uv run pytest tests/unit/test_amsgrad.py tests/unit/test_reddi_online.py tests/integration/test_p11_prototype.py
uv run math-check --problem P11 --output results/p11.json
for seed in 0 1 2; do
  uv run math-experiment --problem P11 --seed "$seed" --output "results/p11-experiment-seed-$seed.json"
done
```

The checker covers 50 regular cases and five adversarial cases. The experiment JSON records the two optimizer trajectories, online losses, regret, configuration, budgets, runtime, and the independent check of the resulting metrics. Use a different output path for each seed.

## Project guide

- Course requirements, revised scope, work packages, and deliverables. [Project specification](docs/PROJECT_SPEC.md) · [Lecturer brief](docs/Capstone_Project_Topics.pdf)
- Anchor ownership, dependencies, status, and links to individual problem documents. [Problem registry](PROBLEMS.md) · [Problem template](docs/PROBLEM_TEMPLATE.md)
- Implementation and verification. [Shared interfaces](docs/INTERFACES.md) · [Optimizers](src/math_of_computing/optimizers/README.md) · [Landscapes](src/math_of_computing/landscapes/README.md) · [Verification](src/math_of_computing/verification/README.md)
- Shared evidence and final deliverables. [Discovery log](docs/DISCOVERY_LOG.md) · [Results](results/) · [Report](report/) · [Presentation](presentation/)

Implement adapters in the corresponding package under `src/math_of_computing` and add targeted tests under `tests`. Each runnable adapter registers once in its own module. See the [contributor rules and problem completion gate](AGENTS.md).

## WP B adaptive methods

[Adam bias correction (P06)](docs/problems/P06.md) checks `expected_m` and `expected_m_corrected` after `t` updates. The checker covers 50 stationary tasks and four adversarial cases. See the [interfaces](docs/INTERFACES.md#wp-b-adapters) and [executable walkthrough](docs/WP_B_WALKTHROUGH.ipynb).

```bash
uv run pytest tests/unit/test_adam.py tests/unit/test_adamw.py tests/unit/test_adagrad.py tests/unit/test_logistic_regression.py tests/unit/test_package_b_scaffolds.py tests/unit/test_p06_adam_bias.py tests/integration/test_p06_adaptive_logistic.py
uv run math-check --problem P06 --output results/P06.json
for seed in 0 1 2; do
  uv run math-experiment --problem P06 --seed "$seed" --output "results/P06-experiment-seed-$seed.json"
done
```

The companion experiment compares AdaGrad, Adam and AdamW with and without decay on the same full-batch logistic data. It records the loss gap to the known minimum and how closely the corrected Adam moment tracks the second gradient. See the [measured results](docs/DISCOVERY_LOG.md#wp-b--bias-correction-and-changing-gradients).
