# Optimizer Arena · LaTeX report plan

**When does convergence theory predict what optimizers actually do, and when does it break?** Start with a quadratic where every step is predictable. Change one assumption at a time about gradient noise, curvature, or memory. End by asking which predictions survive across the Arena.

Follow the [brief, pp. 2 and 6](../docs/Capstone_Project_Topics.pdf) and [eight-anchor scope](../docs/PROJECT_SPEC.md). Use the same order as the [presentation](../presentation/README.md), starting with Lộc, then Trúc, Hoàng, Minh and Quang. The outline proposes a layout, benchmark and evidence to collect. Populate outcomes from saved runs.

## Page budget and LaTeX layout

Keep the Advanced Algorithms VGU title design with five authors, Roman front matter, Arabic body, numbered equations, automatic contents and bibliography. Target **15 physical pages**, counting the cover, a shared abstract and contents page, a shared AI disclosure and workload distribution page, 11 pages of body and one page of references. Show only section headings in the contents. Let body sections flow across pages.

| Section | Pages | LaTeX source under sections/ |
| --- | ---: | --- |
| AI disclosure and workload distribution | 1 shared page | 00-ai-disclosure.tex, 00-workload-distribution.tex |
| 1 Motivation and syllabus connections | 1 | 01-introduction.tex |
| 2 Mathematical foundations | 2.75 | 02-foundations.tex |
| 3 Problem-set design and Arena protocol | 3.5 | 03-design.tex |
| 4 Experimental results | 2.5 | 04-results.tex |
| 5 Discovery log and conclusion | 1.25 | 05-discovery.tex |

Use main.tex for order, metadata.tex for the cover, macros.tex for shared notation and references.bib for sources. Each owner can supply problems/Pxx.tex and results/Pxx.tex under sections/ for inclusion with LaTeX input commands. Use labels such as eq:gd, design:p01 and result:p01 to connect the update, reference answer and observation. Keep the complete rule-by-rule solutions in [the problem documents](../docs/problems/).

## AI disclosure and workload distribution

After the abstract and contents, state how the team used AI for coding and preparing the report and presentation. State each member's responsibility for their assigned work and ability to explain it. List each member's optimizer, landscape and anchors in the individual contributions table. In the report allocation table, give each member's name and link to their report sections. The team owns the shared report sections. List student IDs on the cover.

## 1. Motivation and syllabus connections

Open with two paths from the same point in a narrow valley. Why can one step size make progress while another oscillates or diverges? Explain why learning needs repeated updates, pose the research question, and preview the scope. The syllabus subsection draws on the course ZIP and whiteboard review and connects linear algebra, calculus, numerical methods, probability, and hypothesis testing to the project.

## 2. Mathematical foundations

**2.1 Optimization problem.** Define parameters, objective, feasible set, minimizer and the gradient available at step t. Distinguish full gradients, stochastic estimates and online losses with a fixed comparator. Define convergence, contraction and regret where used.

**2.2 Nine optimizers.** Give each method one update equation, its rationale and one limitation. Share notation for velocity, moments and elementwise operations. Use the exact initialization, epsilon and decay conventions of the adapters.

- GD, heavy-ball and Nesterov move from the current gradient to momentum and look-ahead. Explain conditioning and transient oscillation.
- SGD reduces per-update data cost when subsampling is available. Explain persistent variance at a constant step.
- RMSProp rescales coordinates using recent squared gradients. Explain sensitivity to changing scales.
- Adam combines first and second moments. AdamW decouples decay. Contrast both with AdaGrad's cumulative squared gradients and shrinking steps.
- AMSGrad retains a running maximum. Explain how a past spike can constrain future steps.

**2.3 Five landscapes.** Use one compact table with the variables, objective, derivative and challenge for each row. Include the quadratic gradient Hx and conditioning, Rosenbrock's two partial derivatives and curved valley, logistic cross-entropy and sigmoid residual, the tanh MLP's half mean squared error and chain rule, and Reddi's online linear loss, slope and interval constraint. The stochastic quadratic reuses the quadratic objective.

**Proof sketches.** Diagonalize the quadratic update to obtain the multiplier 1 − ηλ and its stability interval. Expand Adam's first moment as a geometric sum under constant mean. Refer back to these equations in §3 and explain why changing MLP curvature limits the quadratic analogy.

## 3. Problem-set design and Arena protocol

**3.1 From repository to evidence.** Follow one seeded instance through [the code](../src/math_of_computing/). A landscape supplies loss and derivatives. An optimizer updates parameters and state. The environment applies hyperparameter actions and fixes the stochastic context within a step. A problem generator supplies concrete inputs. Each invariant tests a named mathematical property. The checker compares a submission with independent references and returns a score and individual outcomes. Experiment runners record trajectories and budgets. Explain central differences and the single checker command in the [specification](../docs/PROJECT_SPEC.md).

**3.2–3.9 Anchor problems.** For each row, state the question, cite the relevant §2 equation, derive the reference answer briefly and justify the tolerance. Include two or more named invariants, how at least 50 regular instances vary, and the rationale and expected outcomes for every adversarial variant. Use a shared compact table for repeated fields. Copy exact checks from the linked statements.

| Design | Anchor and reference reasoning | Corresponding experimental subsection |
| --- | --- | --- |
| 3.2 | [P01](../docs/problems/P01.md) Balance endpoint magnitudes to find the optimal GD step. Address κ = 10⁶ and μ = 0. | 4.1 Predicted and measured parameter contraction, ±1% criterion |
| 3.3 | [P02](../docs/problems/P02.md) Derive heavy-ball parameters from modal characteristic roots. | 4.2 Spectral radius and finite-time transients |
| 3.4 | [P03](../docs/problems/P03.md) Examine the top mode across 2/L and its initial amplitude. | 4.3 Growth, boundary oscillation and missing top mode |
| 3.5 | [P04](../docs/problems/P04.md) Substitute the GD step into the smoothness inequality. | 4.4 Sufficient-decrease inequality and slack |
| 3.6 | [P19](../docs/problems/P19.md) Propagate covariance under stable dynamics and finite noise variance. Classify Cauchy noise. | 4.5 Empirical covariance error and exceptional cases |
| 3.7 | [P17](../docs/problems/P17.md) Derive GD and RMSProp sharpness ratios. Explain saddle probes and eigenpair checks. | 4.6 Sharpness traces and classifications for both methods |
| 3.8 | [P06](../docs/problems/P06.md) Derive raw and corrected first-moment expectations. | 4.7 Moment errors, followed by the companion logistic experiment |
| 3.9 | [P11](../docs/problems/P11.md) Sum the cycle slopes to determine the comparator and examine adaptive scaling. | 4.8 Projected Adam and AMSGrad paths and regret |

**3.10 Optimizer Arena setup.** Plan all nine methods on all five landscapes for seeds 0, 1 and 2, giving 135 planned runs per configuration. Verify coverage explicitly. The current Arena runner covers selected scenarios. Use the per-scenario artifacts referenced in [the results README](../results/README.md) and report actual coverage against the plan.

- Match data, initialization and applicable random streams within a landscape and seed. State how SGD obtains noise or minibatches. Flag deterministic repeats and full-gradient SGD equivalents.
- Predeclare equal tuning allowances, learning-rate selection, stopping rules, gradient or sample budgets and failure criteria. Record iterations and wall time. Apply the same feasible interval and online sequence to every Reddi run.
- Compare objective gaps where the optimum is known, loss otherwise, and average regret on Reddi. Define the rate estimator and fitting window where applicable. Report median and range across seeds plus failure counts. Keep units local to each landscape.

## 4. Experimental results

Open with one compact table of regular and adversarial passes over totals, per-invariant outcomes and difficulty spread. Define difficulty by the reasoning required, such as direct substitution, spectral analysis or trajectory classification. Explain the grouping.

Use **one short subsection per anchor** in the order above. Give the prediction, measurement or checker evidence, tolerance, verdict and one sentence explaining the outcome. For analytical tasks show numerical checks of the identity. Identify each run by artifact and seed.

- Mark **PASS** when all required cases and invariants pass and **FAIL** when a required check fails. Show missing evidence as pending during drafting. Record verification status separately. A correctly detected divergence or inapplicable edge can pass.
- Work through one saved P01 instance in §4.1 and one P19 instance in §4.5. Show inputs, rule, substitution, reference value, observation and decision.
- End with **4.9 Optimizer Arena results**. Present a nine-by-five table with metric and direction per column, seed spread and failures. Explain one change in relative performance using the assumptions from §2.

## 5. Discovery log and conclusion

Compile [one shared log](../docs/DISCOVERY_LOG.md) with nine labeled entries, one per anchor and one for the Arena. Give each a prediction, a consequential surprise or failed attempt, evidence linked to §4, and the assumption that explains it. Finish with a short answer to the opening question and the limits of the tested settings.

## Build the draft

Run from the repository root with LaTeX, BibTeX and T5 Vietnamese font encoding support installed. On Debian and Ubuntu, `texlive-lang-other` provides T5 support.

```sh
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

The PDF is written to `report/build/main.pdf`. Edit `metadata.tex` for the cover details and `sections/` for the writing prompts. The cover reuses the VGU logo supplied in the team's Advanced Algorithms report.
