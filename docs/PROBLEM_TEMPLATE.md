# PXX — Short title

- **Owner:** A–E
- **Document status:** proposal-required / approved / implemented / verified
- **Python metadata status:** `draft` until runnable, `implemented` while under review, then `verified` after every completion gate passes
- **Type:** anchor / extension
- **Dependency:** independent, or exact provider and interface
- **Optimizer(s):**
- **Landscape(s):**
- **Source:** primary citation with theorem, equation, algorithm, or section

## Mathematical foundation

State every assumption, the relevant result, and why the source supports this problem.

## Problem statement

Given … compute, derive, or verify … . State exactly what a submission must return.

## Input and submission

Define types, shapes, domains, units, conventions, and invalid inputs. Define every output field.

## Reference answer (R1)

Give an independent formula or numerical method. State absolute/relative tolerances and justify them.

## Invariants (R3)

1. **Name:** expression, assumptions, expected result, and justification.
2. **Name:** expression, assumptions, expected result, and justification.

## Adversarial variants (R4)

1. Concrete input, expected output, and the assumption or bug it probes.
2. Concrete input, expected output, and category: degenerate, ill-conditioned, or reasoning-breaking.

When a theorem does not apply, the correct answer is an explicit classification or alternative result—not a forced theorem conclusion.

## Generator (R5)

Define seed mapping, ranges, constraints, and why at least 50 regular instances retain one solution structure. Adversarial cases are additional.

## Checker (R2)

Describe validation, independent reference, invariant scoring, pass threshold, non-finite handling, and the evidence that one call stays below 10 seconds. Include at least one deliberately incorrect submission that must fail.

## Worked solution (R6)

Number each derivation step and name the rule or fact that justifies it. Address exceptional adversarial cases where the regular derivation changes.

## Optional investigation

State a falsifiable hypothesis, fixed configuration/seeds, metrics, and which shared discovery-log finding will synthesize the observed evidence.

## Review

Record the internal 10-point score from `PROJECT_SPEC.md`, reviewer, date, and unresolved conditions. All R1–R6 gates remain mandatory.
