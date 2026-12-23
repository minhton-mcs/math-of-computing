# Problems

This package is discovered automatically. Draft files stay here but do not register; draft registration is rejected.

1. Complete the matching `pXX_short_name.py` for one of the eight anchors listed in [the registry](../../../PROBLEMS.md).
2. Keep one Python file per problem. Use the [problem template](../../../docs/PROBLEM_TEMPLATE.md) to finalize the statement and worked solution in `docs/problems/PXX.md` for each required anchor.
3. Set metadata to `implemented` and call `register_problem(...)` once at the bottom of the completed Python file.
4. Add targeted tests proving 50 deterministic instances, two invariants, two adversarial cases, accepted references, rejected wrong answers, and runtime below 10 seconds.
5. Mark metadata `verified` only after the [completion gate](../../../AGENTS.md#problem-completion-gate) passes; then update the [problem registry](../../../PROBLEMS.md).

Run `math-check --problem PXX --output results/PXX.json`. See [`../verification/README.md`](../verification/README.md) for what it executes and writes. Never register a draft or template.
