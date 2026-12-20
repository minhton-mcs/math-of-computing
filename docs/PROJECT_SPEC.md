# Project specification · Topic 3, Optimizer Arena

Use the [lecturer brief](Capstone_Project_Topics.pdf) for the course rules (pp. 1–3) and Topic 3 (p. 6). The project counts for 30% of the course. Each group selects a different topic. The default group size is 3–4. The lecturer approved a five-member team and the additional SGD adapter.

## Current scope

The team reported a scope update on 19 December 2026. Only the [eight Topic 3 anchors](../PROBLEMS.md) are required. The discovery log remains required and cross-domain hooks are optional. The bundled PDF still gives the original 20-problem minimum and cross-domain requirement. Apply the update to the project plan and checks below. The remaining course requirements are unchanged.

## Goal and artefact

**Research question** — _When does convergence theory predict what optimizers actually do, and when does it break?_

Build eight common-interface optimizers plus the approved SGD adapter and five landscapes. P19 also uses a stochastic quadratic wrapper. Benchmark across seeds, measure convergence rates, and expose the iterate as environment state with hyperparameter actions. See the [work package table](#work-packages) and [shared interfaces](INTERFACES.md).

## Ground rules

- Numerical implementations use NumPy/SciPy, not PyTorch, JAX, TensorFlow, or autograd.
- Every gradient is handwritten and verified by central differences in float64 with error below `1e-6`; the near-zero convention is in `INTERFACES.md`.
- One full CPU training run takes at most 30 minutes; each checker takes at most 10 seconds.
- Runs are offline. Data is seeded synthetic data or bundled data below 5 MB. The PDF permits pretrained weight downloads only for optional bonus work. None are needed for Topic 3.
- At least one topic setting is exactly solvable and checked against its closed form. Decreasing loss alone is not correctness evidence.

## Problem-set requirements

| ID | Required for every problem unless noted |
| --- | --- |
| R1 | Closed-form or numeric answer with a stated tolerance; no manual grading. |
| R2 | `check(submission, task)` returns pass/fail, score in `[0,1]`, and per-invariant results. |
| R3 | Each problem declares at least two named, testable mathematical identities or inequalities. Report each result separately. |
| R4 | Each problem has at least two distinct adversarial variants. At least one per problem is degenerate, ill-conditioned or designed to break a reasoning step. |
| R5 | Changing seed/inputs produces at least 50 instances with one solution structure. |
| R6 | Step-by-step worked solution; every step names its rule or fact. |
| R7 | Compile one project discovery log with hypotheses, dead ends, evidence and insights. |
| R8 | One command runs every required anchor checker on every instance and writes a results file. |

Review R3 and R4 separately for every anchor. Each owner documents the named mathematical checks and adversarial inputs with expected outcomes in their problem statement.

The eight anchors require eight checkers, eight worked solutions, at least 16 named invariants and 400 regular instances. Count at least two adversarial cases per anchor, for at least 416 cases overall. Run all additional cases supplied by each owner.

Run `uv run math-check --output results/checker_results.json` for R8. Inspect `summary.missing_verified_anchors` and case totals. Every required ID must be a verified anchor and every case must pass.

```bash
uv run math-experiment --arena
```

The arena benchmarks seeds 0–2 and saves configurations, budgets, trajectories, rates, runtime and outcomes in `results/arena.json`. Use `--arena --seed N` for one arena seed or `--all --seed N` for the registered problem experiments at that seed. [Arena report](INTERFACES.md#optimizer-arena)

For R7, explain what the team expected, what happened and which assumptions account for the difference. Link findings to reproducible evidence in the [shared log](DISCOVERY_LOG.md).

## Anchor problems

The [problem registry](../PROBLEMS.md) lists owners, dependencies, expected answers, and links to the individual statements.

## Work packages

| Package | Optimizers | Landscape and theory ownership | Problems |
| --- | --- | --- | --- |
| A | GD, heavy-ball, Nesterov | Quadratic; classical rate theory | P01–P04 (4) |
| B | AdaGrad, Adam, AdamW | Logistic regression; adaptive updates | P06 (1) |
| C | AMSGrad | Reddi online problem | P11 (1) |
| D | RMSProp | MLP, backprop, HVP and sharpness | P17 (1) |
| E | SGD | Rosenbrock, stochastic quadratic and Lyapunov analysis | P19 (1) |

### Lecturer-PDF edge-case ownership

The four topic-level edge cases on page 6 of the lecturer PDF are mandatory
adversarial cases in the named problem; they are not satisfied merely by the
general R4 gate. The problem owner owns the corresponding task, independent
reference answer, checker behavior, and worked-solution discussion.

| PDF edge case | Package | Problem | Required treatment |
| --- | --- | --- | --- |
| `kappa = 10^6` | A | P01 | Check the optimal GD step and contraction on `H = diag(1, 10^6)` without estimating the rate from an impractically long trajectory. |
| `mu = 0` | A | P01 | Classify the loss of strong convexity: `kappa` and the unique minimax step are not defined as in the strongly convex theorem, and uniform linear parameter contraction disappears. |
| Near-saddle higher-order landscape | D | P17 | Check `a3-near-saddle-quartic` in the [P17 adversarial variants](problems/P17.md#adversarial-variants-r4). |
| Heavy-tailed gradient noise | E | P19 | Use Cauchy gradient noise to classify the stationary covariance as undefined rather than forcing the finite-covariance Lyapunov formula. |

Each owner proposes, derives, implements, checks, documents, and defends their problems. The repository scaffold already supplies shared discovery, environment, checker, and experiment mechanisms; every package registers and tests its own work.

A owns four anchors. B, C, D and E each own one. The five independent anchors are P01–P04 and P06. P11 needs B’s Adam, P17 needs A’s GD and P19 needs A’s quadratic.

### Internal two-week schedule

- **Week 1** — Freeze the shared interfaces, finish the nine optimizers and five landscapes, and complete P01–P04 and P06. Prototype Reddi and edge-of-stability experiments early and retain evidence for the discovery log.
- **Week 2:** integrate P11, P17, and P19; run all experiments and checkers; synthesize one project-wide discovery log; write the report; prepare the presentation; cross-review and freeze the project.

### Milestones under the revised scope

The dates and topic focus follow pp. 3 and 6 of the brief. The problem targets below reflect the current plan.

| Week | Project deliverable | Topic 3 focus |
| --- | --- | --- |
| 7 · Kickoff | Choose topic and group, submit a one-page proposal. | Define the theory-versus-observation question. |
| 9 · M1 | Working core and five problems with working checkers. | Optimizer library and quadratics. |
| 11 · M2 | Instance generator and integration of the remaining anchors. | Adam, AMSGrad and Lyapunov analysis. |
| 14 · Freeze | Eight verified anchors, all checks passing and a draft discovery log. | Edge of stability and the environment interface. |
| 15 · Final | Submit the repository and report, present and answer individual questions. | Explain where predictions held or failed. |

The two-week plan above is internal. The PDF suggests dividing the work across first-order theory, adaptive methods, stochastic analysis and the benchmark harness. The team uses packages A–E and the shared scaffold.

## Deliverables and grading

1. Repository: artefact, problem set, generators, checkers, solutions, discovery evidence, and reproducible results.
2. Report of 10–15 pages. Allocate 1–2 to motivation and syllabus links, 2–3 to mathematics with proofs or sketches, 3–4 to problems, invariants, edge rationale and generation, 2–3 to pass rates, difficulty spread and example solutions, 1–2 to the compiled discovery log and half a page to individual contributions.
3. Presentation, 15 minutes.
4. Individual questioning: each member defends their own work.

| Course criterion (original point allocation) | Points |
| --- | ---: |
| Mathematical correctness | 6 |
| Checkers and invariants (R2–R3) | 6 |
| Edge cases (R4) | 4 |
| Instance generator (R5) | 3 |
| Worked solutions (R6) | 3 |
| Discovery log (R7) | 3 |
| Reproducibility (R8) | 2 |
| Report and presentation | 2 |
| Individual questioning | 1 |

Course pass: at least 15/30 and R1, R2, and R8 satisfied.

### Internal problem review

Score each proposal/implementation out of 10: mathematical foundation and source 2; independent answer/tolerance 2; invariants 1; adversarial cases 1; generator 1; checker discrimination/runtime 2; worked solution 1. Approval requires at least 8/10 and every R1–R6 gate, regardless of score.

## Primary reference bank

- Heavy-ball: [Polyak (1964)](https://doi.org/10.1016/0041-5553(64)90137-5)
- AdaGrad: [Duchi, Hazan, and Singer (2011)](https://jmlr.org/papers/v12/duchi11a.html)
- Adam: [Kingma and Ba (2015)](https://arxiv.org/abs/1412.6980)
- AdamW: [Loshchilov and Hutter (2019)](https://arxiv.org/abs/1711.05101)
- Adam failure and AMSGrad: [Reddi, Kale, and Kumar (2018)](https://openreview.net/references/pdf?id=HJRTlSAPf)
- Stationary SGD: [Mandt, Hoffman, and Blei (2017)](https://www.jmlr.org/papers/v18/17-214.html)
- Edge of stability: [Cohen et al. (2021)](https://arxiv.org/abs/2103.00065)

A reference supports the exact theorem, recurrence, or phenomenon used; it does not automatically validate a team-authored exercise.
