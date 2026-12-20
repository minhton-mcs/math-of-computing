"""Code shape for a problem adapter. This template is never registered."""

from typing import Any, Sequence

from math_of_computing.core import AdversarialCase, CheckResult, ProblemMetadata


class ProblemTemplate:
    """Replace every method and register only after the implementation gate passes."""

    metadata = ProblemMetadata(
        problem_id="P00",
        owner="A",
        kind="extension",
        status="draft",
        title="Replace with an approved title",
        dependency="Independent",
        optimizers=("replace-me",),
        landscapes=("replace-me",),
        source="Replace with a primary reference and precise location",
        invariant_names=("replace-invariant-1", "replace-invariant-2"),
    )

    def generate(self, seed: int) -> Any:
        raise NotImplementedError

    def reference_solution(self, task: Any) -> Any:
        raise NotImplementedError

    def adversarial_cases(self) -> Sequence[AdversarialCase]:
        raise NotImplementedError

    def incorrect_submissions(self, task: Any) -> Sequence[Any]:
        raise NotImplementedError

    def check(self, submission: Any, task: Any) -> CheckResult:
        raise NotImplementedError


# Copy this file as pXX_<short_name>.py, replace every placeholder, and add the
# registration call only after targeted contract tests pass.
