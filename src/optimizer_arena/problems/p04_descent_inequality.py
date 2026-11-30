"""P04 draft: the smoothness descent inequality."""

from optimizer_arena.core import ProblemMetadata
from optimizer_arena.problems._problem_template import ProblemTemplate


class P04DescentInequality(ProblemTemplate):
    metadata = ProblemMetadata(
        problem_id="P04",
        owner="A",
        kind="anchor",
        status="draft",
        title="Smoothness descent inequality for GD",
        dependency="Independent",
        optimizers=("gd",),
        landscapes=("quadratic",),
        source="Lecturer PDF; Boyd and Vandenberghe, Convex Optimization",
        invariant_names=("step-bound", "descent-inequality"),
    )
