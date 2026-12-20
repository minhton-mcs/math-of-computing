# Shared discovery log

This is one compiled account of what the project learned across work packages. It is not a daily journal, commit history, or collection of five individual logs. During implementation, retain only substantive evidence; near the freeze, merge related observations into the findings below and remove repetition.

The final 1–2 page report section should explain a coherent progression: what the team expected, what it tried, what failed or surprised it, what the evidence supports, and how the mathematics explains the outcome.

## Compiled finding template

### Finding — Short claim

- **Question and hypothesis:** the shared question and the prediction made before interpreting results.
- **Contributing work:** relevant problem IDs, work packages, revisions, configurations, seeds, and result/figure paths.
- **Attempts and dead ends:** approaches that failed or exposed a mistaken assumption; include only those that changed the team's understanding.
- **Combined evidence:** the most relevant measurements or checker results across the contributing work.
- **Interpretation:** what the evidence supports, what remains uncertain, and which theorem, derivation, or assumption explains it.
- **Project impact:** how the finding changed a problem, checker, experiment, interface, or conclusion.
- **Cross-domain connection:** where applicable, state the precise connection and its limits.

### Finding — Edge-of-stability trajectories are reproducible only bit-for-bit

- **Question and hypothesis:** can a P17 checker compare a submitted GD trajectory with its own replay using ordinary float64 tolerances? Expected yes, since the gradient formula is the same.
- **Contributing work:** P17 (WP D), `landscapes/mlp.py`, `problems/_sharpness.py`; `d = 1, m = 4`, 33 points, `y = sin(3x)`, `eta = 1`, 1,000 GD steps, seeds 0–49.
- **Attempts and dead ends:** a prototype and the final landscape implement the same gradient with a different operation order. For seed 0 the median of the last five normalized sharpness ratios was 1.075 in the prototype and 1.058 in the landscape; seeds 1 and 2 gave 0.989 vs 1.012 and 1.013 vs 1.012. Plain power iteration also failed to converge in 2,000 iterations at seed 0, step 0, where the top Hessian eigenvalues are 0.3392 and 0.3361; block iteration resolved it.
- **Combined evidence:** with the trajectory fixed by the landscape replay, all 50 seeds are classified `observed`: `r_0` in `[0.163, 0.188]`, final-window medians in `[0.978, 1.074]`, smallest decision margin 0.026. The HVP estimator agrees with dense `eigh` within `1.7e-10` relative error over 10 seeds × 21 checkpoints.
- **Interpretation:** at the edge of stability the top mode sits at `|1 - eta lambda| ≈ 1`, so rounding differences are not damped and the iterates diverge between implementations, while the summary statistic stays in the same band. The phenomenon is robust; the individual trajectory is not.
- **Project impact:** P17 defines its trajectory as the float64 replay with the `mlp` gradient, checks losses against that replay, and applies its decision rule to ratios rather than comparing paths across implementations. The estimator keeps the block fallback.
- **Cross-domain connection:** sensitive dependence on initial conditions in a marginally stable discrete dynamical system; not yet developed beyond this observation.

### Finding — RMSProp trains at the preconditioned edge of stability; its starting ratio is a warm-up artifact

- **Question and hypothesis:** does full-batch RMSProp on the P17 network show the edge-of-stability pattern for its preconditioned sharpness `lambda_max(P^-1 H)`, `P = diag(sqrt(v) + epsilon)`, as Cohen et al. (2022, arXiv:2207.14484, Section 4) report for adaptive methods? Expected the GD pattern: a ratio `r = eta lambda / 2` that starts low, rises, and hovers near 1.
- **Contributing work:** P17 part (b) and the P17 experiment (WP D); `optimizers/rmsprop.py`, `problems/_sharpness.py`, `experiments/p17_edge_of_stability.py`, `results/P17_experiment.json`. Checker configuration: `eta = 0.01`, `rho = 0.9`, `epsilon = 1e-8`, 1,000 steps, checkpoints every 50, seeds 0–49. Experiment: seed 0, `eta` = 0.0025–0.04, 3,000 steps, checkpoints every 25. Checkpoint `k` is preconditioned by `v_{k+1}`, the average used by the step from `theta_k`.
- **Attempts and dead ends:** a prototype evaluated `r_0` with `P = I`, because `v_0 = 0` gives `P = epsilon I` and the meaningless `r_0 = eta lambda / (2 epsilon)`; using `v_{k+1}` removed that artifact. The GD rule, which requires `r_0 < 0.9`, then classified 18 of 50 seeds `not_observed` although all 50 end near 1. A first version of part (b) dropped the rise condition and this log recorded that RMSProp "does not sharpen into" the edge. The experiment's denser checkpoints refuted that: by step 10 every seed is at most `0.18`, and the ratio then rises. Part (b) now tests the rise at the first checkpoint after the averaging time `1/(1 - rho)`.
- **Combined evidence:** without bias correction `v_1 = (1 - rho) g_0^2`, which makes `r_0` exactly `sqrt(10) = 3.162` times the value with `v_1 = g_0^2` (mean ratio over 50 seeds). `r_0` spans `[0.181, 6.684]`; at step 50 every seed lies in `[0.109, 0.206]`; final-window medians span `[0.994, 1.006]`, tighter than GD's `[0.978, 1.074]`; all 50 seeds are `observed` with smallest margin `0.094`. In the sweep, every `eta` from 0.0025 to 0.04 settles at a final-20% median within `3e-4` of 1, while the raw-Hessian ratio `eta lambda_max(H) / 2` stays at `0.007–0.07`. For `eta <= 0.005` the loss never rises after reaching the edge, and for `eta = 0.01` it rises on 1 of 2,900 steps, with the ratio at 1; for `eta >= 0.02`, 44–50% of steps after reaching the edge raise the loss. The HVP estimator agrees with dense `eigh` within `1.8e-10`.
- **Interpretation:** the stability threshold `2/eta` applies to the preconditioned sharpness, and RMSProp equilibrates there across a 16-fold range of `eta`, as Cohen et al. (2022) report. The early spike is a warm-up artifact of the zero-initialized, uncorrected second moment; once `v` has averaged over about `1/(1 - rho)` steps, the ratio starts low and rises. The raw Hessian sharpness stays far below `2/eta`, so a GD-style sharpness measurement would wrongly conclude that RMSProp is nowhere near the edge. Not established: why small `eta` sits at the edge with (almost) no loss increases, and why the final band is tighter than GD's. One candidate is that the preconditioner shrinks with the gradient, raising `P^-1 H` toward the threshold without moving `theta` into sharper regions; the raw ratio staying small is consistent with this but does not prove it.
- **Project impact:** P17 part (b) checks the `< 0.9` condition at `rmsprop_rise_index` (step 50) rather than step 0, and rejects the raw `lambda_max(H)` as an answer. A1 shows that the stationary-start rule matters more for RMSProp than for GD: `g = 0` keeps `v = 0`, giving ratio `5e5` at a point that never moves. The experiment's GD arm awaits WP A's `gd`.
- **Cross-domain connection:** stability of a linear iteration `x <- (I - eta P^-1 H) x` under the similarity transform `D H D`, `D = P^-1/2`: a preconditioner rescales the stability threshold rather than removing it. The warm-up artifact is the zero-initialization bias that Adam corrects by dividing by `1 - beta^t`; P06 treats the first-moment case, and this is its second-moment analogue.

## Final compilation gate

- Findings synthesize evidence from the project rather than listing activities chronologically.
- Every empirical claim points to reproducible results and configurations.
- Dead ends are meaningful reasoning lessons, not routine coding errors.
- Observations and interpretations are clearly separated.
- At least one finding develops a defensible cross-domain connection.
- Contributors and source problems remain traceable without creating separate personal logs.

Candidate connections include momentum as a damped oscillator and stationary SGD as an Ornstein–Uhlenbeck/Langevin approximation with a Lyapunov fluctuation relation. Include one only when the project's evidence and mathematics justify it.
