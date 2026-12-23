# Results

Run the commands from the repository root. Set `--output PATH` to write to a different file.

| Command | Output |
| --- | --- |
| `uv run math-check` | `results/checker_results.json` for the eight required anchors |
| `uv run math-check --all --output results/all_checker_results.json` | `results/all_checker_results.json` for all registered problems |
| `uv run math-experiment --arena` | `results/arena.json` for the three-seed Arena |
| `uv run math-experiment --problem PXX --seed N` | `results/experiment_results.json` for one problem and seed |

Use distinct output paths for experiments you want to compare. Commit the final reproducible result files. [Result format](../docs/INTERFACES.md#registries-and-results) · [Discovery log and evidence](../docs/DISCOVERY_LOG.md)
