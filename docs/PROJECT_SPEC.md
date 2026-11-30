# Project specification

Labels used below:

- **Required:** stated in `Capstone_Project_Topics.pdf`.
- **Approved:** lecturer-approved team exception reported by the team.
- **Project decision:** the team's implementation policy.

## Goal and artefact

**Required:** Answer: _When does convergence theory predict what optimizers actually do, and when does it break?_

Build these common-interface optimizers:

| Optimizer | Core behavior |
| --- | --- |
| GD | Fixed step along the current full gradient. |
| Heavy-ball | GD plus a velocity recurrence using the previous update. |
| Nesterov | Momentum with the gradient evaluated at a look-ahead iterate. |
| AdaGrad | Coordinatewise steps scaled by accumulated squared gradients. |
| RMSProp | Coordinatewise steps scaled by an exponential average of squared gradients. |
| Adam | Bias-corrected exponential first and second moments. |
| AdamW | Adam with weight decay decoupled from the gradient moments. |
| AMSGrad | Adam-family update with a nondecreasing maximum second-moment scale. |
| SGD | **Approved addition:** GD driven by a seeded stochastic gradient context. |

Required landscapes:

| Landscape | Required role |
| --- | --- |
| Quadratic | `f(x)=1/2 x^T Hx`, symmetric `H`, controlled `mu`, `L`, and `kappa=L/mu`; exact spectral answers. |
| Rosenbrock | Nonconvex curved valley with analytic gradient, Hessian, and known minimizer. |
| Logistic regression | Seeded synthetic/bundled data with handwritten gradient and Hessian structure. |
| Small MLP | Handwritten forward/backward passes, HVPs, and sharpness measurement. |
| Reddi online problem | Published convex sequence exposing Adam non-convergence and AMSGrad behavior. |

A stochastic quadratic wrapper supports SGD analysis; it is not a sixth required landscape. The experiment runner supports multiple seeds and records convergence measurements; the environment exposes iterate state with hyperparameter actions.

## Ground rules

- Numerical implementations use NumPy/SciPy, not PyTorch, JAX, TensorFlow, or autograd.
- Every gradient is handwritten and verified by central differences in float64 with error below `1e-6`; the near-zero convention is in `INTERFACES.md`.
- One full CPU training run takes at most 30 minutes; each checker takes at most 10 seconds.
- Runs are offline. Data is seeded synthetic data or bundled data below 5 MB.
- At least one topic setting is exactly solvable and checked against its closed form. Decreasing loss alone is not correctness evidence.

## Problem-set requirements

| ID | Required for every problem unless noted |
| --- | --- |
| R1 | Closed-form or numeric answer with a stated tolerance; no manual grading. |
| R2 | `check(submission, task)` returns pass/fail, score in `[0,1]`, and per-invariant results. |
| R3 | At least two testable identities or inequalities. |
| R4 | At least two adversarial variants; one is degenerate, ill-conditioned, or reasoning-breaking. |
| R5 | Changing seed/inputs produces at least 50 instances with one solution structure. |
| R6 | Step-by-step worked solution; every step names its rule or fact. |
| R7 | One compiled project discovery log with hypotheses, dead ends, insights, and a cross-domain connection. |
| R8 | One command runs every checker on every instance and writes a results file. |

Minimum scale: 20 problems, 20 checkers, 20 worked solutions, 40 invariants, 40 adversarial variants, and 1,000 regular instances. **Project decision:** adversarial cases are additional, yielding at least 1,040 total cases.

## Anchor problems

| ID | Owner | Result | Optimizer | Landscape | Dependency |
| --- | --- | --- | --- | --- | --- |
| P01 | A | Optimal GD `eta=2/(L+mu)` and rate `(kappa-1)/(kappa+1)`, measured within ±1%. | GD | Quadratic | Independent |
| P02 | A | Polyak heavy-ball parameters and asymptotic rate `(sqrt(kappa)-1)/(sqrt(kappa)+1)`. | Heavy-ball | Quadratic | Independent |
| P03 | A | GD unstable above `2/L`, with actual trajectory distinguished from global instability. | GD | Quadratic | Independent |
| P04 | A | Smoothness descent inequality for `eta<=1/L`. | GD | Smooth/quadratic | Independent |
| P06 | B | Adam first-moment bias correction is unbiased under stationary mean. | Adam | Synthetic gradients | Independent |
| P11 | C | Adam fails on the published online counterexample; AMSGrad uses the paper's remedy. | Adam, AMSGrad | Reddi | B's Adam |
| P17 | D | Full-batch GD sharpness approaches roughly `2/eta`. | GD | MLP | A's GD |
| P19 | E | Stationary SGD covariance solves the discrete Lyapunov equation. | SGD | Stochastic quadratic | A's quadratic |

The formulas' assumptions, tolerances, and adversarial interpretations belong in each problem specification, not in the registry summary.

## Work packages

| Package | Optimizers | Landscape and theory ownership | Problems |
| --- | --- | --- | --- |
| A | GD, heavy-ball, Nesterov | Quadratic; classical rate theory | P01–P05 (5) |
| B | AdaGrad, Adam, AdamW | Logistic regression; adaptive updates | P06–P09 (4) |
| C | AMSGrad | Reddi online problem | P10–P13 (4) |
| D | RMSProp | MLP, backprop, HVP and sharpness | P14–P17 (4) |
| E | SGD | Rosenbrock, stochastic quadratic and Lyapunov analysis | P18–P21 (4) |

### Lecturer-PDF edge-case ownership

The four topic-level edge cases on page 6 of the lecturer PDF are mandatory
adversarial cases in the named problem; they are not satisfied merely by the
general R4 gate. The problem owner owns the corresponding task, independent
reference answer, checker behavior, and worked-solution discussion.

| PDF edge case | Package | Problem | Required treatment |
| --- | --- | --- | --- |
| `kappa = 10^6` | A | P01 | Check the optimal GD step and contraction on `H = diag(1, 10^6)` without estimating the rate from an impractically long trajectory. |
| `mu = 0` | A | P01 | Classify the loss of strong convexity: `kappa` and the unique minimax step are not defined as in the strongly convex theorem, and uniform linear parameter contraction disappears. |
| Near-saddle higher-order landscape | D | P17 | Use the fixed one-hidden-unit MLP saddle case to show that the edge-of-stability conclusion is not applicable to a trajectory trapped at a saddle. |
| Heavy-tailed gradient noise | E | P19 | Use Cauchy gradient noise to classify the stationary covariance as undefined rather than forcing the finite-covariance Lyapunov formula. |

Each owner proposes, derives, implements, checks, documents, and defends their problems. The repository scaffold already supplies shared discovery, environment, checker, and experiment mechanisms; every package registers and tests its own work.

The total problem allocation is A–E = 5/4/4/4/4. In Week 1, C completes the three independent AMSGrad extensions P10, P12, and P13; its interdependent Reddi anchor P11 remains in Week 2. P13 is a proposal slot and requires an approved question, landscape, and primary reference before implementation.

### Internal two-week schedule

- **Week 1:** freeze the shared interfaces; review and approve the 13 extension proposals, each with a primary reference; finish nine optimizers, five landscapes, and all 18 independent problems. Prototype Reddi and edge-of-stability risks early and retain substantive evidence for later synthesis.
- **Week 2:** integrate P11, P17, and P19; run all experiments and checkers; synthesize one project-wide discovery log; write the report; prepare the presentation; cross-review and freeze the project.

This is an internal compression, not a replacement for the official milestones: Week 7 proposal; Week 9 core artefact plus five checked problems; Week 11 15 problems plus generator; Week 14 freeze with at least 20; Week 15 final submission.

## Deliverables and grading

1. Repository: artefact, problem set, generators, checkers, solutions, discovery evidence, and reproducible results.
2. Report, 10–15 pages: motivation/syllabus 1–2; mathematics 2–3; problem design 3–4; results 2–3; compiled discovery log 1–2; contributions 0.5.
3. Presentation, 15 minutes.
4. Individual questioning: each member defends their own work.

| Course criterion | Points |
| --- | ---: |
| Mathematical correctness | 6 |
| Checkers and invariants (R2–R3) | 6 |
| Edge cases (R4) | 4 |
| Instance generator (R5) | 3 |
| Worked solutions (R6) | 3 |
| Discovery log and cross-domain connection (R7) | 3 |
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
