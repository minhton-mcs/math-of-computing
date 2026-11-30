"""P03 draft: the GD spectral stability boundary."""

from optimizer_arena.core import ProblemMetadata
from optimizer_arena.problems._problem_template import ProblemTemplate


class P03GDStability(ProblemTemplate):
    metadata = ProblemMetadata(
        problem_id="P03",
        owner="A",
        kind="anchor",
        status="draft",
        title="GD stability and divergence above 2/L",
        dependency="Independent",
        optimizers=("gd",),
        landscapes=("quadratic",),
        source="Lecturer PDF; Boyd and Vandenberghe, Convex Optimization",
        invariant_names=("spectral-boundary", "unstable-mode"),
    )
