# Math of Computing agent guide

Use the lecturer PDF for course requirements and `docs/PROJECT_SPEC.md` for the team-reported scope update, approved five-person team and SGD addition. The required set is the eight anchors. Cross-domain hooks are optional.

## Read before changing

- **Requirements:** Read `docs/PROJECT_SPEC.md` before planning scope, ownership, grading, deliverables, optimizers, landscapes, or anchors.
- **Interfaces:** Read `docs/INTERFACES.md` before changing shared Python types, optimizers, landscapes, environments, runners, or result formats.
- **Problems:** Read `PROBLEMS.md` and `docs/PROBLEM_TEMPLATE.md` before proposing, implementing, reviewing, or renaming a problem.
- **Verification:** Read `src/math_of_computing/verification/README.md` before implementing a landscape gradient or registering a problem checker.
- **Synthesis:** Read `docs/DISCOVERY_LOG.md` when contributing experimental evidence or compiling the shared project findings. Preserve provenance and record real results only.

## Work rules

1. Use NumPy/SciPy for numerical implementation. Write gradients by hand and verify them in float64 with the central-difference contract.
2. Keep runs offline and seeded. A checker finishes within 10 seconds; a full CPU training run finishes within 30 minutes.
3. Implement through the shared interfaces. Preserve flat finite float64 parameters, explicit state, frozen per-step stochastic context, and non-mutating inputs.
4. Keep references independent: a checker must not derive its expected answer through the implementation being checked.
5. Update `README.md`, `PROBLEMS.md`, tests, and the relevant interface document in the same change whenever commands, status, or behavior changes.
6. Preserve compliance gates. Run targeted tests while developing, then run `pytest`; report expected incomplete-project failures rather than skipping or weakening them.
7. Work directly in the appropriate `optimizers`, `landscapes`, `problems`, or `experiments` package. Draft files have no registration call; add exactly one `register_*` call in the same file only when its adapter is runnable. Never edit registry storage or central import lists.

## Problem completion gate

Mark a problem `verified` only when all of these exist and agree:

- approved question, assumptions, primary reference, owner, optimizer, landscape, and dependency classification;
- machine-checkable answer with justified tolerance;
- at least two named invariants and two adversarial cases, including one degenerate, ill-conditioned, or reasoning-breaking case;
- at least 50 deterministic regular instances with one solution structure;
- checker returning pass/fail, score in `[0, 1]`, and per-invariant results within 10 seconds;
- independent reference submission, at least one rejected incorrect submission, and a rule-citing worked solution;
- passing targeted contract tests and an updated `PROBLEMS.md` row.
