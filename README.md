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

## Project guide

- Course requirements, revised scope, work packages, and deliverables. [Project specification](docs/PROJECT_SPEC.md) · [Lecturer brief](docs/Capstone_Project_Topics.pdf)
- Anchor ownership, dependencies, status, and links to individual problem documents. [Problem registry](PROBLEMS.md) · [Problem template](docs/PROBLEM_TEMPLATE.md)
- Implementation and verification. [Shared interfaces](docs/INTERFACES.md) · [Optimizers](src/math_of_computing/optimizers/README.md) · [Landscapes](src/math_of_computing/landscapes/README.md) · [Verification](src/math_of_computing/verification/README.md)
- Shared evidence and final deliverables. [Discovery log](docs/DISCOVERY_LOG.md) · [Results](results/) · [Report](report/) · [Presentation](presentation/)

Implement adapters in the corresponding package under `src/math_of_computing` and add targeted tests under `tests`. Each runnable adapter registers once in its own module. See the [contributor rules and problem completion gate](AGENTS.md).
