"""P01 draft: optimal fixed-step GD on a quadratic."""

from optimizer_arena.core import ProblemMetadata
from optimizer_arena.problems._problem_template import ProblemTemplate


class P01OptimalGD(ProblemTemplate):
    metadata = ProblemMetadata(
        problem_id="P01",
        owner="A",
        kind="anchor",
        status="draft",
        title="Optimal GD step and contraction rate",
        dependency="Independent",
        optimizers=("gd",),
        landscapes=("quadratic",),
        source="Lecturer PDF; Boyd and Vandenberghe, Convex Optimization",
        invariant_names=("optimal-step", "spectral-contraction"),
    )
