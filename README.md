# Optimizer Arena

Mathematics of Computing capstone, Topic 3: investigate when optimizer convergence theory predicts observed behavior and when it breaks. The repository will contain a NumPy/SciPy optimizer library, five test landscapes, reproducible experiments, and at least 20 machine-checkable mathematics problems.

## Team

| Student ID | Name |
| ---: | --- |
| 21026029 | Tôn Thất Nhật Minh |
| 21026010 | Phạm Việt Hoàng |
| 21026007 | Nguyễn Đức Lộc |
| 21026042 | Nguyễn Thế Quang |
| 21026022 | Lê Vũ Thanh Trúc |

Work packages A–E are intentionally not mapped to names yet. The shared execution scaffold is already provided; each package owns and tests its registered work. See [PROBLEMS.md](PROBLEMS.md).

## Setup

Python 3.11 or newer is required.

With uv:

```bash
uv sync --all-extras
```

With pip:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

## Commands

```bash
# Contract and compliance tests (initially red by design)
uv run pytest

# Validate registered work without the final inventory gates
uv run pytest -m "not compliance"

# All implemented problem checkers; writes the required results file
uv run arena-check --output results/checker_results.json

# One problem
uv run arena-check --problem P01 --output results/P01.json

# All or one registered experiment
uv run arena-experiment --all
uv run arena-experiment --problem P01
```

Inside an activated pip environment, omit `uv run`. The all-checker command exits nonzero until the final problem count and all checks are satisfied. Targeted tests and single-problem runs remain useful during development.

## Fill and run a module

Each member owns their module and targeted tests; no central registry edit or file move is needed. Fill or add a file directly in the matching domain folder:

| Work | Folder guide |
| --- | --- |
| Optimizer | [`src/optimizer_arena/optimizers/`](src/optimizer_arena/optimizers/README.md) |
| Landscape | [`src/optimizer_arena/landscapes/`](src/optimizer_arena/landscapes/README.md) |
| Problem code | [`src/optimizer_arena/problems/`](src/optimizer_arena/problems/README.md) |
| Problem statement and solution | `docs/problems/PXX.md` |
| Numerical experiment | [`src/optimizer_arena/experiments/`](src/optimizer_arena/experiments/README.md) |
| Shared gradient and problem checks | [`src/optimizer_arena/verification/`](src/optimizer_arena/verification/README.md) |

The nine optimizer names and eight anchor IDs already have named draft files. Complete a file in place and add its matching `register_*` call once. Draft problems use status `draft`, which the registry refuses to register.

```bash
# Member-owned tests
uv run pytest tests/unit/test_<module>.py tests/integration/test_<problem>.py

# One registered problem and experiment
uv run arena-check --problem PXX --output results/PXX.json
uv run arena-experiment --problem PXX --output results/PXX_experiment.json
```

## Navigate

- [Project specification](docs/PROJECT_SPEC.md): requirements, deliverables, grading, anchors, work packages, and timeline.
- [Shared interfaces](docs/INTERFACES.md): Python contracts and numerical conventions.
- [Problem registry](PROBLEMS.md): ownership, status, dependencies, and references.
- [Problem template](docs/PROBLEM_TEMPLATE.md): required contents of every problem.
- [Discovery log](docs/DISCOVERY_LOG.md): shared synthesis of evidence, dead ends, findings, and cross-domain insight.
- [Lecturer brief](docs/Capstone_Project_Topics.pdf): authoritative course source.

Implementation lives under `src/optimizer_arena`; tests mirror its modules under `tests`. Final outputs belong in `results`, `report`, and `presentation`.
