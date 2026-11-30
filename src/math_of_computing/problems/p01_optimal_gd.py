"""P01 draft: optimal fixed-step GD on a quadratic."""

from math_of_computing.core import ProblemMetadata
from math_of_computing.problems._problem_template import ProblemTemplate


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
