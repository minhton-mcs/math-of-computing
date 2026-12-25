# Optimizer Arena · LaTeX report plan

**When does convergence theory predict what optimizers actually do, and when does it break?** Start with a quadratic where every step is predictable. Change one assumption at a time about gradient noise, curvature, or memory. End by asking which predictions survive across the Arena.

Follow the [brief, pp. 2 and 6](../docs/Capstone_Project_Topics.pdf) and [eight-anchor scope](../docs/PROJECT_SPEC.md). Use the same order as the [presentation](../presentation/README.md), starting with Lộc, then Trúc, Hoàng, Minh and Quang. Populate outcomes from saved runs.

## Page budget and LaTeX layout

Use A4 paper with 19 mm side margins and 25 mm top and bottom margins. Use compact line and heading spacing, with paragraph breaks marked by indentation. Use one unnumbered opening page for the VGU title, workload distribution, AI disclosure, and the reproducibility commands. Start Arabic page numbering at the introduction, number equations by section, and generate the bibliography automatically. Let body sections flow across pages and keep the report within **10–15 physical pages**.

| Section | Pages | LaTeX source under sections/ |
| --- | ---: | --- |
| Title, workload distribution, AI disclosure, and reproducibility | 1 shared page | 00-cover.tex, 00-workload-distribution.tex, 00-ai-disclosure.tex, 00-reproducibility.tex |
| 1 Motivation and syllabus connections | 1 | 01-introduction.tex |
| 2 Mathematical foundations | 2.75 | 02-foundations.tex |
| 3 Problem-set design | 3.5 | 03-design.tex |
| 4 Experimental results | 2.5 | 04-results.tex |
| 5 Discovery log | 1.25 | 05-discovery.tex |

Use main.tex for order, metadata.tex for the cover, macros.tex for shared notation and references.bib for sources. Each owner can supply problems/Pxx.tex and results/Pxx.tex under sections/ for inclusion with LaTeX input commands. Use labels such as eq:gd, design:p01 and result:p01 to connect the update, reference answer and observation. Keep the complete rule-by-rule solutions in [the problem documents](../docs/problems/).

## Workload distribution and AI disclosure

Below the title, list each member's student ID, optimizer, landscape, and anchors in the individual contributions table. In the report allocation table, give each member's name and link to their report sections. The team owns the shared report sections. Below the report allocation table, state how the team used AI for coding and preparing the report and presentation. State each member's responsibility for their assigned work and ability to explain it.

## 1. Motivation and syllabus connections

The introduction explains why optimizer choice depends on the geometry of the loss, the cost of computing gradients, and the noise in an update. It introduces the research questions and outlines the report. The syllabus subsection connects course concepts to training steps.

## 2. Mathematical foundations

**2.1 Optimization problem.** The formulation introduces the objective shared by methods within a comparison, distinguishes the Arena's gradient modes and online losses, and uses the presentation mindmap to recap the nine optimizers.

**2.2 Nine optimizers.** Give each optimizer a numbered subsection with its update, rationale and limitation. Share notation for velocity, moments and elementwise operations. Use the exact initialization, epsilon and decay conventions of the adapters.

- GD follows the current gradient. Explain sensitivity to conditioning.
- SGD reduces per-update data cost when subsampling is available. Explain persistent variance at a constant step.
- Momentum (heavy-ball) carries the previous displacement. Explain transient oscillation.
- Nesterov evaluates the gradient at a look-ahead point.
- AdaGrad illustrates coordinate imbalance and scales by cumulative squared gradients. Explain why effective learning rates can shrink over time.
- RMSProp rescales coordinates using recent squared gradients. Explain sensitivity to changing scales.
- Adam combines first and second moments and corrects their initialization bias.
- AdamW applies weight decay outside the adaptive moment update.
- AMSGrad retains a running maximum. Explain how a past spike can constrain future steps.

**2.3 Five landscapes.** Give each landscape a numbered subsection with its variables, objective, derivative and challenge. Cover the quadratic gradient Hx and conditioning, Rosenbrock's two partial derivatives and curved valley, the tanh MLP's half mean squared error and chain rule, logistic cross-entropy and sigmoid residual, and Reddi's online linear loss, slope and interval constraint. The stochastic quadratic reuses the quadratic objective.

**Proof sketches.** Diagonalize the quadratic update to obtain the multiplier 1 − ηλ and its stability interval. Refer to the update equations in §2.2 and explain why changing MLP curvature limits the quadratic analogy. The derivation of Adam's initialization bias appears in §3.7.

## 3. Problem-set design

**3.1–3.8 Anchor problems.** For each anchor, state the question, cite the relevant §2 equation, derive the reference answer briefly and justify the tolerance. Include two or more named invariants and explain how at least 50 regular instances vary. Give each adversarial variant a bullet with a bold case name, its inputs, expected outcome, and rationale. Copy exact checks from the linked statements.

| Design | Anchor and reference reasoning | Corresponding experimental subsection |
| --- | --- | --- |
| 3.1 | [P01](../docs/problems/P01.md) Balance endpoint magnitudes to find the optimal GD step. Address κ = 10⁶ and μ = 0. | 4.1 Predicted and measured parameter contraction, ±1% criterion |
| 3.2 | [P02](../docs/problems/P02.md) Derive heavy-ball parameters from modal characteristic roots. | 4.2 Spectral radius and finite-time transients |
| 3.3 | [P03](../docs/problems/P03.md) Examine the top mode across 2/L and its initial amplitude. | 4.3 Growth, boundary oscillation and missing top mode |
| 3.4 | [P04](../docs/problems/P04.md) Substitute the GD step into the smoothness inequality. | 4.4 Sufficient-decrease inequality and slack |
| 3.5 | [P19](../docs/problems/P19.md) Propagate covariance under stable dynamics and finite noise variance. Classify Cauchy noise. | 4.5 Empirical covariance error and exceptional cases |
| 3.6 | [P17](../docs/problems/P17.md) Derive GD and RMSProp sharpness ratios. Explain saddle probes and eigenpair checks. | 4.6 Sharpness traces and classifications for both methods |
| 3.7 | [P06](../docs/problems/P06.md) Derive raw and corrected moment expectations, then show how initialization affects the first and later Adam steps. | 4.7 Moment errors, followed by the companion logistic experiment |
| 3.8 | [P11](../docs/problems/P11.md) Sum the cycle slopes to determine the comparator and examine adaptive scaling. | 4.8 Projected Adam and AMSGrad paths and regret |

## 4. Experimental results

Open with one compact table of regular and adversarial passes over totals, per-invariant outcomes and difficulty spread. Define difficulty by the reasoning required, such as direct substitution, spectral analysis or trajectory classification. Explain the grouping.

Use **one short subsection per anchor** in the order above. Give the prediction, measurement or checker evidence, tolerance, verdict and one sentence explaining the outcome. For analytical tasks show numerical checks of the identity. Identify each run by artifact and seed.

- Mark **PASS** when all required cases and invariants pass and **FAIL** when a required check fails. Show missing evidence as pending during drafting. Record verification status separately. A correctly detected divergence or inapplicable edge can pass.
- Work through one saved P01 instance in §4.1 and one P19 instance in §4.5. Show inputs, rule, substitution, reference value, observation and decision.

## 5. Discovery log

Use the [shared discovery log](../docs/DISCOVERY_LOG.md) to group the anchor entries under each member's name. Give each entry a prediction, a consequential surprise or failed attempt, evidence linked to §4, and the assumption that explains it.

## Build the draft

Run from the repository root with LaTeX, BibTeX, the `titlesec` package, the `IEEEtran` bibliography style and T5 Vietnamese font encoding support installed. On Debian and Ubuntu, `texlive-latex-extra` provides `titlesec`, `texlive-publishers` provides `IEEEtran` and `texlive-lang-other` provides T5 support.

```sh
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

The PDF is written to `report/build/main.pdf`. Edit `metadata.tex` for the cover details and `sections/` for the report text and remaining prompts. The mindmap PDF in `assets/` comes from [OptimizerMap.vue](../presentation/components/OptimizerMap.vue). The cover reuses the VGU logo supplied in the team's Advanced Algorithms report.

To regenerate the P06 learning-curves figure from the saved seed-0 results, run `python3 report/assets/render-p06-learning-curves.py` from the repository root with `pdflatex`, `standalone`, and `pgfplots` installed.

To regenerate the P17 edge-of-stability figure, run `.venv/bin/python report/assets/render-p17-edge-of-stability.py` from the repository root with the project and the same LaTeX packages installed. The script replays seed 0, checks it against `results/checker_results.json`, and saves the plotted trace in `results/P17-trace-seed-0.json`.
