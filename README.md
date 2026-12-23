# Math of Computing

This Optimizer Arena capstone, Topic 3 of the [lecturer brief](docs/Capstone_Project_Topics.pdf), asks when convergence theory predicts observed optimizer behavior. It provides nine NumPy optimizers, five landscapes, reproducible experiments, eight automatically checked anchor problems and four optional extensions.

## Team

| Student ID | Name |
| ---: | --- |
| 21026029 | Tôn Thất Nhật Minh |
| 21026010 | Phạm Việt Hoàng |
| 21026007 | Nguyễn Đức Lộc |
| 21026042 | Nguyễn Thế Quang |
| 21026022 | Lê Vũ Thanh Trúc |

## Setup

Use Python 3.11 or newer. Choose one setup option and run its commands from the repository root.

### With `uv`

```bash
uv sync --all-extras
```

Then use the `uv run` commands below.

### With `pip`

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

To install the test dependencies as well, use `python -m pip install ".[dev]"` in the same environment. With the environment active, drop `uv run` from the commands below. For example, run `math-check --output results/checker_results.json`, `math-experiment --arena`, or `pytest` directly.

## Check the problems

The [project specification](docs/PROJECT_SPEC.md#current-scope) records the team’s scope update. The eight Topic 3 anchors and the discovery log are required. Cross-domain connections and the four extensions are optional.

```bash
uv run math-check --output results/checker_results.json
```

The default run covers 424 cases across the eight anchors, including 400 seeded regular instances and 24 adversarial cases. The JSON records pass/fail, score, and per-invariant results for each case. The command exits nonzero if an anchor is missing or any case fails, including cases that exceed the 10-second budget. For submission, also check that `summary.unverified_anchors` is empty. [JSON result format](docs/INTERFACES.md#registries-and-results)

Use `--problem PXX` to check one problem. To include all four extensions for a total of 638 cases, run:

```bash
uv run math-check --all --output results/all_checker_results.json
```

The [problem registry](PROBLEMS.md) links the eight statements and rule-by-rule worked solutions required by R1–R6. The [discovery log](docs/DISCOVERY_LOG.md) records the evidence for R7. The commands above produce the checker evidence for R8.

## Test the implementation

```bash
uv run pytest
```

Targeted contract tests cover [dependency and gradient rules](tests/contracts/test_numerical_and_dependency_rules.py), [generated and adversarial cases, rejected answers, and checker runtime](tests/contracts/test_problem_contract.py), and [project inventory](tests/contracts/test_project_compliance.py).

## Run the experiments

```bash
uv run math-experiment --arena
```

The Arena runs six problem experiments and a noisy Rosenbrock comparison on seeds 0–2. It writes configurations, budgets, trajectories, and outcomes to `results/arena.json`. Use `--arena --seed N` for one Arena seed. Use `--problem PXX --seed N` for one registered problem experiment or `--all --seed N` for every registered experiment. Use a distinct `--output` path to save each run. [Arena measurements](docs/INTERFACES.md#optimizer-arena) · [Saved Arena results](results/arena.json)

## Build the deliverables

- **Report, 10–15 pages.** Run `cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex` to write `report/build/main.pdf`. [Report guide](report/README.md)
- **Presentation, 15 minutes.** Run `cd presentation && npm ci && npm run dev` to open the deck. Run `npm run export` from `presentation/` to write `presentation/build/optimizer-arena.pdf`. [Presentation guide](presentation/README.md) · [Live deck](https://minhton-mcs.github.io/math-of-computing/)
