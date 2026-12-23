# Optimizers

This package is discovered automatically. Draft files remain unregistered; completed files register in place.

1. Open the named optimizer file here and implement the [`Optimizer` interface](../../../docs/INTERFACES.md#optimizer).
2. Keep one optimizer per file. Use the required registry name (`gd`, `heavy-ball`, `nesterov`, `adagrad`, `rmsprop`, `adam`, `adamw`, `amsgrad`, or `sgd`).
3. Add `register_optimizer(YourOptimizer())` once at the bottom when complete.
4. Add member-owned unit tests, including state, first-step indexing, non-mutation, float64 output, and algorithm-specific equations.
5. Run the targeted tests and then `uv run pytest`.

Do not edit `registry.py`.
