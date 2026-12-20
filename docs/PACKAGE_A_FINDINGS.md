# Package A empirical evidence for shared discovery log (owner A)

## Finding 1 — exact contraction is more trustworthy than a long-rate fit at high condition number

- **Question/hypothesis:** For SPD quadratics with very large κ, the best fixed GD step satisfies η*=2/(L+μ) and parameter contraction ρ=(κ−1)/(κ+1). Long-run slope fitting would become expensive when κ=10^6.
- **Contributing work:** P01; `results/PACKAGE_A_CHECKS_LOCAL.json`, edge `pdf-kappa-million`.
- **Evidence:** H=diag(1,10^6) yields η*=2/1000001 and ρ=999999/1000001. A single matrix-vector multiplication checks the contraction exactly up to floating-point error. No repeated million-step iteration is needed.
- **Lesson:** use spectral decomposition and independently computable invariants instead of merely trusting descending loss plots.

## Finding 2 — heavy-ball transients and asymptotic acceleration differ

- **Question/hypothesis:** Polyak momentum has asymptotic spectral rate O((sqrt(κ)−1)/(sqrt(κ)+1)), but it may not reduce the loss monotonically.
- **Contributing work:** P02 and `results/PACKAGE_A_EXPERIMENTS_LOCAL.json`; H=diag(1,100), seed 0, 80 steps, zero starting velocity.
- **Local numerical evidence:** At iteration 0 the loss is 0.8804887895 for both methods. At iteration 10: fixed-step GD = 0.5902014160, heavy-ball = 5.8032135049 (momentum overshoot). At iteration 80: GD = 0.03588683528, heavy-ball ≈ 2.1292641e-10.
- **Interpretation:** a high transient loss does not contradict improved asymptotic convergence. On endpoint eigenmodes the recurrence has repeated roots, giving polynomial factors kρ^k.
- **Cross-domain connection:** This is analogous to a damped inertial oscillator: stored kinetic energy can cause temporary overshoot while the long-run envelope decays faster. The analogy explains non-monotone trajectories, not stochastic generalization properties.

## Finding 3 — an unstable operator does not imply every trajectory diverges

- **Question/hypothesis:** η>2/L yields spectral radius >1, but trajectories starting orthogonal to the unstable eigenvector can still contract.
- **Contributing work:** P03 edge `unexcited-unstable` and P04 `step-too-large`.
- **Evidence:** With H=diag(1,10), η=0.22, the top-mode factor is -1.2, but x0=(1,0) has zero top-mode projection. Its actual trajectory follows factor 0.78 instead.
- **Project impact:** checkers separate the operator-level classification from `unstable_mode_excited`, rather than incorrectly declaring every start divergent.

**Scope and provenance:** These values are reproducible local test outputs from a contract-equivalent harness; the unchanged remote GitHub repository's complete test suite has not yet been executed. Transfer only verified local observations to the compiled shared `docs/DISCOVERY_LOG.md` after peer review.
