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
- **Optional connection** — If a finding uses another field, explain the relationship and its limits.

## Final compilation gate

- Findings synthesize evidence from the project rather than listing activities chronologically.
- Every empirical claim points to reproducible results and configurations.
- Dead ends are meaningful reasoning lessons, not routine coding errors.
- Observations and interpretations are clearly separated.
- Contributors and source problems remain traceable without creating separate personal logs.

### WP B — Bias correction and changing gradients

P06 predicts an unbiased corrected first moment when the gradient mean stays fixed. Could we use the corrected moment as the current gradient during full-batch logistic training? At step two the recurrence gives $m_2^{\mathrm{corrected}}-g_2=\beta_1(g_1-g_2)/(1+\beta_1)$. A change in the gradient should therefore leave a measurable difference.

The [WP B experiment](../src/math_of_computing/experiments/p06_adaptive_logistic.py) starts every method at zero on the same 36 observations per seed. Each gets 150 full-batch updates at learning rate 0.1. The table gives the second-step discrepancy for Adam and the final gaps to the exact minimum of the unregularized loss.

| Seed and evidence | Adam discrepancy | AdaGrad gap | Adam gap | AdamW gap (decay 0.1) |
|---|---:|---:|---:|---:|
| [0](../results/P06-experiment-seed-0.json) | 0.02261 | 1.32e-3 | 9.21e-9 | 1.03e-4 |
| [1](../results/P06-experiment-seed-1.json) | 0.02261 | 4.79e-3 | 8.83e-9 | 2.87e-4 |
| [2](../results/P06-experiment-seed-2.json) | 0.00558 | 1.03e-4 | 4.65e-9 | 2.47e-5 |

The difference matched the two-step formula for all seeds. Bias correction normalizes the historical weights while retaining information from the first gradient. AdamW without decay matched Adam throughout. Decay reduced the final parameter norm and increased the unregularized loss gap on these runs. These finite runs use one learning rate and do not establish an asymptotic ranking.

The first generator let the bias fall below the checker tolerance on 10 of 50 regular tasks. We moved this limiting behavior into a named adversarial case and require a measurable bias on every regular instance.
