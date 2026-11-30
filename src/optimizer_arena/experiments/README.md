# Experiments

Use this folder for reproducible numerical runs that compare an optimizer's observed behavior with a problem's mathematical prediction. A problem needs an experiment only when its question requires empirical evidence.

1. Copy `_template.py` here as `pXX_short_name.py`.
2. Use registered optimizer and landscape adapters; record the seed, configuration, budget, metrics, and runtime in `ExperimentResult`.
3. Add `register_experiment(YourExperiment())` once at the bottom when the experiment runs.
4. Test a small deterministic configuration. Keep full runs out of checker tests and below the 30-minute CPU limit.
5. Run `arena-experiment --problem PXX --output results/PXX_experiment.json`.

Do not register a placeholder or edit `registry.py`. Checkers prove answer correctness quickly; experiments collect longer numerical evidence for the report and discovery log.
