# Landscapes

This package is discovered automatically. Draft files remain unregistered; completed files register in place.

1. Open the existing module for your landscape, `quadratic.py`, `rosenbrock.py`, `logistic_regression.py`, `mlp.py`, or `reddi_online.py`.
2. Implement initialization, loss, handwritten gradient, and deterministic gradient-check cases. Complete the HVP in `mlp.py` and projection in `reddi_online.py`; add other capabilities only when the problem requires them.
3. Add `register_landscape(YourLandscape())` once at the bottom when complete.
4. Test float64 shapes, non-mutation, analytic results, and central-difference relative error below `1e-6`.
5. Run the targeted tests and then `pytest -m "not compliance"`.

Required registry names are `quadratic`, `rosenbrock`, `logistic-regression`, `mlp`, and `reddi-online`. Do not edit `registry.py`.

The stochastic quadratic for P19 belongs in `quadratic.py` as an unregistered wrapper; it is not a sixth required landscape.

See [`../verification/README.md`](../verification/README.md) for the reusable gradient checker and command.
