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

## Final compilation gate

- Findings synthesize evidence from the project rather than listing activities chronologically.
- Every empirical claim points to reproducible results and configurations.
- Dead ends are meaningful reasoning lessons, not routine coding errors.
- Observations and interpretations are clearly separated.
- Contributors and source problems remain traceable without creating separate personal logs.
