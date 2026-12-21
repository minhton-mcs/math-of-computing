# Shared discovery log

This is one compiled account of what the project learned across work packages. It is not a daily journal, commit history, or collection of five individual logs. During implementation, retain only substantive evidence; near the freeze, merge related observations into the findings below and remove repetition.

The final 1–2 page report section should explain a coherent progression: what the team expected, what it tried, what failed or surprised it, what the evidence supports, and how the mathematics explains the outcome.

## Compiled finding template

### Finding — Short claim

- **Question and hypothesis:** the shared question and the prediction made before interpreting results.
- **Contributing work:** relevant problem IDs, work packages, revisions, configurations, seeds, and result/figure paths.
- **Attempts and dead ends:**
  - Calling `solve_discrete_lyapunov` at `ρ(A) = 1`, either `η = 2/L` or a zero Hessian eigenvalue, raises `LinAlgError` instead of returning an answer, so the checker requires an explicit `unstable_or_boundary` classification.
  - The check `η < 2/L` alone is not enough: with `H = diag(0,1)` the null-space coordinate is a random walk, so stability needs `0 < ηλ_i < 2` for every eigenvalue.
- **Combined evidence:** the most relevant measurements or checker results across the contributing work.
- **Interpretation:** what the evidence supports, what remains uncertain, and which theorem, derivation, or assumption explains it.
- **Project impact:** how the finding changed a problem, checker, experiment, interface, or conclusion.
- **Optional connection** — If a finding uses another field, explain the relationship and its limits.

## Findings

### P01 — One step certifies the optimal GD rate even at high condition number

WP A predicted that the optimal fixed GD step balances the two endpoint eigenmodes. For the Arena quadratic with $H = \operatorname{diag}(1,20)$, this gives a parameter contraction of $19/21$. The rate measured from the square root of loss was $0.904761905$ on each of seeds 0–2. [P01 worked solution](problems/P01.md) · [Three-seed Arena report](../results/arena.json)

At $\kappa = 10^6$, the contraction is so close to one that fitting a long trajectory adds work to a calculation that can be checked in one step. In `pdf-kappa-million`, $H = \operatorname{diag}(1,10^6)$ gives $\eta^\star = 2/1000001$ and $\rho^\star = 999999/1000001$. The endpoint multipliers have opposite signs and equal magnitude, so one matrix-vector product recovers the norm ratio to floating-point precision. The local harness passed this case and `pdf-mu-zero`, where a zero eigenvalue leaves a flat direction and rules out uniform parameter contraction. [Package A local checker results](../results/PACKAGE_A_CHECKS_LOCAL.json)

### P02 — Heavy-ball overshoots even when its asymptotic rate is faster

WP A expected Polyak's heavy-ball parameters to give a smaller asymptotic spectral radius than optimal fixed-step GD on $H = \operatorname{diag}(1,100)$. Both methods started from the same seed-0 iterate, and heavy-ball used zero initial velocity. The local harness recorded these losses over 80 updates. [P02 worked solution](problems/P02.md) · [Package A local experiment results](../results/PACKAGE_A_EXPERIMENTS_LOCAL.json)

| Updates | GD loss | Heavy-ball loss |
| ---: | ---: | ---: |
| 0 | 0.880489 | 0.880489 |
| 10 | 0.590201 | 5.803214 |
| 80 | 0.0358868 | $2.12926\times 10^{-10}$ |

Heavy-ball's loss rose above its starting value before falling well below the GD loss. The endpoint recurrences have repeated roots of magnitude $\rho=9/11$, so their solutions can include a factor of $k$ multiplying $\rho^k$. The spectral radius describes the asymptotic rate and permits transient growth. A damped inertial oscillator can similarly overshoot even as its long-run amplitude decays.

### P03 — An unstable GD mode drives divergence only when it is excited

WP A expected $\eta > 2/L$ to make the GD update unstable on a positive definite quadratic. In `unexcited-unstable`, $H = \operatorname{diag}(1,10)$ and $\eta = 0.22$ give multipliers $0.78$ and $-1.2$. Starting from $x_0=(1,0)$ leaves the expanding component at zero, so this trajectory contracts by $0.78$ per step even though the operator has spectral radius $1.2$. The local checker accepted the reference answer, which reports operator stability and unstable-mode excitation separately. [P03 worked solution](problems/P03.md) · [Package A local checker results](../results/PACKAGE_A_CHECKS_LOCAL.json)

### P04 — Sufficient decrease can hold with a flat direction and fail on an excited steep mode

WP A expected the smoothness-based decrease bound to hold for $0<\eta\le 1/L$ even when strong convexity fails. The local checker passed `psd-flat-direction` with $H = \operatorname{diag}(0,8)$ and $\eta=1/8$. The flat mode contributes zero to the gradient, leaving the loss decrease governed by the other mode. In `step-too-large`, $H = \operatorname{diag}(1,8)$, $\eta=2.1/8$ and $x_0=(0,1)$ give an excited top-mode multiplier of $-1.1$. Squaring that multiplier gives a one-step loss increase from $4$ to $4.84$. [P04 worked solution](problems/P04.md) · [Package A local checker results](../results/PACKAGE_A_CHECKS_LOCAL.json)

The saved Package A checker and experiment files came from a local harness equivalent to the shared core. The checkout reproduced the P01–P04 checker results and the P02 seed-0 loss trace. [Original Package A notes](PACKAGE_A_FINDINGS.md)

### Finding — SGD's noise floor follows the exact discrete Lyapunov equation, not its small-step limit

- **Question and hypothesis:** does constant-step SGD on a quadratic settle at the covariance the theory predicts? Prediction made beforehand: the exact discrete recursion `Σ = AΣAᵀ + η²C/B` matches the observed covariance within sampling error, and the continuous Ornstein–Uhlenbeck limit `HΣ + ΣH = ηC/B` under-predicts it at moderate `ηλ`.
- **Contributing work:** P19 (WP E), using WP A's quadratic and WP E's SGD adapter. Experiment `math-experiment --problem P19 --seed {0,1,2}`, with `H = diag(1,3)`, `C = [[1,.4],[.4,1]]`, `η = 0.4`, `B = 2`, 20,000 steps and 200 burn-in steps.
- **Attempts and dead ends:**
  - The first draft accepted any `η < 2/L` as stable. The singular-Hessian case `H = diag(0,1)` disproved that: the null-space coordinate is a random walk, so every `0 < ηλ_i < 2` is required.
  - Calling `solve_discrete_lyapunov` at `ρ(A) = 1` raises `LinAlgError` instead of returning an answer, so the checker requires an explicit `unstable_or_boundary` classification.
- **Combined evidence:**
  - Relative Frobenius error against the empirical covariance:

    | Prediction | Seed 0 | Seed 1 | Seed 2 |
    | --- | --- | --- | --- |
    | Lyapunov | 1.2% | 1.5% | 0.5% |
    | Continuous approximation | 37% | 36% | 36% |

  - With Cauchy noise (`H = 1`, `η = 0.5`), the running second moment at 20k steps was 19010, 8716 and 841 for seeds 0–2. It changed non-monotonically, and the three seeds differed by more than an order of magnitude.
- **Interpretation:**
  - In the scalar case the exact variance is `ηc/(Bλ(2−ηλ))`. The continuous limit drops the factor `2/(2−ηλ)`. With `ηλ ∈ {0.4, 1.2}` that factor is 1.25 and 2.5, which is consistent with the roughly 36% gap.
  - The theory holds when its assumptions hold: finite noise variance and `ρ(I−ηH) < 1`. It fails in the way the derivation predicts when either assumption is removed.
- **Project impact:**
  - P19 has three classifications instead of a forced number.
  - The continuous approximation is one of the checker's rejected wrong answers.
  - The heavy-tailed lecturer case is handled as "undefined", and the checker does not compute a sample variance for it.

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
- **Project impact:** P17 part (b) checks the `< 0.9` condition at `rmsprop_rise_index` (step 50) rather than step 0, and rejects the raw `lambda_max(H)` as an answer. A1 shows that the stationary-start rule matters more for RMSProp than for GD: `g = 0` keeps `v = 0`, giving ratio `5e5` at a point that never moves. The original sweep recorded the RMSProp arm while WP A's GD integration was pending.
- **Cross-domain connection:** stability of a linear iteration `x <- (I - eta P^-1 H) x` under the similarity transform `D H D`, `D = P^-1/2`: a preconditioner rescales the stability threshold rather than removing it. The warm-up artifact is the zero-initialization bias that Adam corrects by dividing by `1 - beta^t`; P06 treats the first-moment case, and this is its second-moment analogue.

### WP B — Bias correction and changing gradients

P06 predicts an unbiased corrected first moment when the gradient mean stays fixed. Could we use the corrected moment as the current gradient during full-batch logistic training? At step two the recurrence gives $m_2^{\mathrm{corrected}}-g_2=\beta_1(g_1-g_2)/(1+\beta_1)$. A change in the gradient should therefore leave a measurable difference.

The [WP B experiment](../src/math_of_computing/experiments/p06_adaptive_logistic.py) starts every method at zero on the same 36 observations per seed. Each gets 150 full-batch updates at learning rate 0.1. The table gives the second-step discrepancy for Adam and the final gaps to the exact minimum of the unregularized loss.

| Seed and evidence | Adam discrepancy | AdaGrad gap | Adam gap | AdamW gap (decay 0.1) |
|---|---:|---:|---:|---:|
| [0](../results/P06-experiment-seed-0.json) | 0.02261 | 1.32e-3 | 9.21e-9 | 1.03e-4 |
| [1](../results/P06-experiment-seed-1.json) | 0.02261 | 4.79e-3 | 8.83e-9 | 2.87e-4 |
| [2](../results/P06-experiment-seed-2.json) | 0.00558 | 1.03e-4 | 4.65e-9 | 2.47e-5 |

The difference matched the two-step formula for all seeds. Bias correction normalizes the historical weights while retaining information from the first gradient.

AdamW with weight decay $\lambda=0$ is exactly Adam for the same initialization, hyperparameters, and gradient evaluations. The decoupled shrinkage term $-\eta\lambda\theta_{t-1}$ vanishes, leaving Adam's moment and parameter updates. The zero-decay control matched Adam's recorded metrics exactly on all three seeds. With decay set to 0.1, the final parameter norm decreased and the unregularized loss gap increased. These finite runs use one learning rate and do not establish an asymptotic ranking.

The first generator let the bias fall below the checker tolerance on 10 of 50 regular tasks. We moved this limiting behavior into a named adversarial case and require a measurable bias on every regular instance.

### WP B — Without bias correction, the zero start inflates Adam's early steps

P06 shows that the raw moments start biased toward zero: with $m_0=0$ and a common mean $\mu$, $\mathbb E[m_t]=(1-\beta_1^t)\mu$, because the missing weight $\beta_1^t$ sits on the zero initial value. The bias decays geometrically rather than accumulating, but $v_t$ forgets its zero start far more slowly than $m_t$. With $\beta_1=0.9$ and $\beta_2=0.999$, $m_t$ recovers 90% of its target by step 22, while $v_t$ needs 2,302 steps. For a constant gradient the uncorrected step is therefore $\eta(1-\beta_1^t)/\sqrt{1-\beta_2^t}$, which is $\sqrt{10}\,\eta\approx3.16\eta$ at $t=1$ and peaks at $6.57\eta$ at $t=12$. The prediction was that removing the correction would enlarge early steps and cause early overshoot.

The [WP B experiment](../src/math_of_computing/experiments/p06_adaptive_logistic.py) adds `adam_uncorrected`, an experiment-local Adam that skips both divisions by $1-\beta^t$, on the same data and hyperparameters.

| Seed and evidence | First step, corrected / raw | Largest raw step (step) | First loss rise, corrected / raw | Rises in steps 1–30, corrected / raw | Final gap, corrected / raw |
|---|---:|---:|---:|---:|---:|
| [0](../results/P06-experiment-seed-0.json) | 0.100 / 0.316 | 0.397 (7) | 26 / 8 | 5 / 8 | 9.21e-9 / 1.18e-9 |
| [1](../results/P06-experiment-seed-1.json) | 0.100 / 0.316 | 0.397 (5) | 31 / 8 | 0 / 12 | 8.83e-9 / 5.80e-9 |
| [2](../results/P06-experiment-seed-2.json) | 0.100 / 0.316 | 0.446 (3) | 17 / 5 | 10 / 12 | 4.65e-9 / 2.51e-9 |

The first raw step matched $\eta(1-\beta_1)/\sqrt{1-\beta_2}$ on every seed. The largest raw step was about $4\eta$ rather than the constant-gradient peak of $6.6\eta$, because the logistic gradient shrinks as the iterate moves. Without correction, the loss first rose 3–4 times earlier and rose more often in the first 30 steps. The extra displacement from those steps stays in the iterate until gradients pull it back. On this convex landscape the iterate recovered, and the uncorrected run ended closer to the minimum on all three seeds. The finite runs show early overshoot, not a worse final result; on a nonconvex landscape the same early displacement could change the basin reached, which these runs do not test.

### WP B — Evaluating logistic loss from logits avoids $\log(0)$

For large logits, the float64 sigmoid can round to $0$ or $1$, so the probability form of binary cross-entropy can evaluate $\log(0)$. We learned to compute the same per-example loss from the logit $z$ and binary label $y$ as $\operatorname{softplus}((1-2y)z)$ using `np.logaddexp(0.0, (1 - 2*y)*z)`. The extreme-logit test uses one example of each label with a shared logit of $\pm1000$ and confirms a finite mean loss of $500$ in both cases. [Logistic landscape](../src/math_of_computing/landscapes/logistic_regression.py) · [Extreme-logit test](../tests/unit/test_logistic_regression.py)

### Finding — Bias-corrected Adam drifts to the wrong boundary on P11

- **Question and hypothesis:** Reddi et al. (2018) prove Adam fails on the periodic 1D sequence without bias correction and remark in Footnote 1 that debiasing does not fix the issue. Prediction made beforehand: WP B's bias-corrected `Adam` will still drift to the worst endpoint $x = +1$ with linear regret (both for $\beta_1 = 0$ and for practical momentum $\beta_1 = 0.9, \beta_2 = 0.99$), while WP C's original Reddi `AMSGrad` ($\hat{v}_t = \max(\hat{v}_{t-1}, v_t)$) converges toward $x^\star = -1$ with vanishing average regret.
- **Contributing work:** P11 (WP C) using WP B's registered `adam`, WP C's registered `amsgrad` (`variant="reddi-original"`), and `reddi-online` via `OptimizationEnvironment` (`experiments/p11_reddi.py`). Reproducible outputs: [seed 0](../results/p11-experiment-seed-0.json), [seed 1](../results/p11-experiment-seed-1.json), [seed 2](../results/p11-experiment-seed-2.json), and [55-case checker run](../results/p11.json).
- **Attempts and dead ends:**
  - *Section 5 momentum horizon & early negative dip:* An initial Section 5 test ($\beta_1 = 0.9, \beta_2 = 0.99, C = 1010, b = 10, m = 101$, starting at $x_1 = 0$) used $\alpha = 0.5$ and $T = 5{,}050$ (50 cycles). Because the initial $+1010$ gradient pulls Adam down to $x = -1$ before the 100 steps of $-10$ reverse it, Adam had only climbed to $+0.570$ (unbiased) / $+0.415$ (bias-corrected) by step 5,050, failing a `> 0.9` drift threshold. Extending the horizon to $T = 20{,}200$ ($\alpha = 1.0$, 200 cycles) cleanly exposed full drift to $x = +1.0$ for both Adam variants with a 0.28 s checker call in the saved run.
  - *Step-1 debiasing cancellation coincidence:* When testing whether original Reddi AMSGrad differs from a bias-corrected variant at step 1 using $\beta_1 = 0.9, \beta_2 = 0.99$, both produced the identical step-1 iterate (`0.45`) despite a $100\times$ difference in $\hat{v}_1$ (`0.04` vs. `4.0`), because $(1 - \beta_1) = 0.1 = \sqrt{1 - \beta_2}$ cancels in the ratio. Separating the two conventions requires $\beta_1 \neq 1 - \sqrt{1 - \beta_2}$ (e.g., $\beta_2 = 0.999$) or multi-step traces.
  - *Adding $\epsilon > 0$ does not rescue Adam:* In the Theorem 6 adversarial case ($\epsilon = 1.0$ inside $\sqrt{v_t + \epsilon}$, $C = 4$, $\beta_2 = 2 / ((1+C^2)C^2)$), Adam ends at $+1$ and AMSGrad ends near $-0.9887$.
- **Combined evidence:**
  - Multi-seed adapter comparison (`bias-corrected-adam-vs-reddi-amsgrad`, `eps = 1e-8`, $\alpha_t = \alpha / \sqrt{t}$):

    | Run | $C$ | $T$ | Adam final $x$ | Adam min $x$ | Adam avg regret | AMSGrad final $x$ | AMSGrad avg regret |
    | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
    | [Seed 0](../results/p11-experiment-seed-0.json) | 8.733 | 993 | $+1.0000$ | $+0.3960$ | 4.5052 | $-0.9956$ | 0.0919 |
    | [Seed 1](../results/p11-experiment-seed-1.json) | 7.606 | 909 | $+1.0000$ | $+0.1273$ | 3.7629 | $-0.9923$ | 0.0716 |
    | [Seed 2](../results/p11-experiment-seed-2.json) | 5.355 | 1023 | $+1.0000$ | $+0.3911$ | 2.2531 | $-0.9928$ | 0.0657 |
    | [Section 5 checker case](../results/p11.json) (original Reddi Adam) | 1010 | 20200 | $+1.0000$ | $-1.0000$ | 0.6247 | $-0.6700$ | 0.5208 |

  - All 50 regular Theorem 1 seeds and all 5 adversarial cases pass in [results/p11.json](../results/p11.json) (`score = 1.0`), with AMSGrad cutting average regret by $34\times$–$53\times$ on seeds 0–2.
- **Interpretation:** Because $(1 - \beta_2^t) \to 1$ exponentially fast while the periodic counterexample repeats indefinitely, the correction’s effect decays over time. On this sequence it does not restore $\Gamma_{t+1} = \sqrt{V_{t+1}}/\alpha_{t+1} - \sqrt{V_t}/\alpha_t \succeq 0$. AMSGrad's running maximum $\hat{v}_t$ prevents the denominator from collapsing during the $-1$ steps. In the zero-momentum setting the spike outweighs the two recovery steps before projection.
- **Project impact:** P11 explicitly names algorithm conventions (`reddi-original`, `reddi-theorem6-eps-inside`, `bias-corrected-adam-vs-reddi-amsgrad`), keeps `AMSGrad(variant="reddi-original")` as the anchor default, tests both zero and nonzero $\beta_1$ through WP B's registered `Adam`, and checks the $C = 2$ degenerate and $C < 2$ reversed-optimum boundaries so the checker cannot be fooled by hardcoding $x^\star = -1$.

### Finding — Optimizer Arena comparisons on Rosenbrock and the MLP

The Arena paired the comparisons across seeds 0–2. For the noisy Rosenbrock experiment, per-step GD and SGD use the same update with the same gradient and step size, so their trajectories should coincide. [Three-seed Arena report](../results/arena.json)

The GD and SGD parameters and clean loss traces agreed on Rosenbrock. After 200 updates, their clean losses ranged from $3.7151$ to $3.9285$, while the look-ahead Nesterov runs ranged from $2.1328$ to $2.4667$ at the same step size and with momentum $0.8$. These reductions describe a fixed budget and noise sequence.

The P17 sweep retained a seed-dependent stability outcome. GD at step size $2.0$ diverged at step 306 on seed 1, and completed the 3,000-step budget on seeds 0 and 2. The benchmark retains the partial loss and sharpness record for seed 1 alongside the completed runs.

## Final compilation gate

- Findings synthesize evidence from the project rather than listing activities chronologically.
- Every empirical claim points to reproducible results and configurations.
- Dead ends are meaningful reasoning lessons, not routine coding errors.
- Observations and interpretations are clearly separated.
- Contributors and source problems remain traceable without creating separate personal logs.
