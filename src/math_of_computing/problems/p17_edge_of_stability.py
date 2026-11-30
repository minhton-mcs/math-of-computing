"""P17 draft: MLP sharpness near the edge of stability."""

from math_of_computing.core import ProblemMetadata
from math_of_computing.problems._problem_template import ProblemTemplate


class P17EdgeOfStability(ProblemTemplate):
    metadata = ProblemMetadata(
        problem_id="P17",
        owner="D",
        kind="anchor",
        status="draft",
        title="MLP sharpness at the edge of stability",
        dependency="WP A: GD",
        optimizers=("gd",),
        landscapes=("mlp",),
        source="Lecturer PDF; Cohen et al. (2021), arXiv:2103.00065",
        invariant_names=("hvp-eigenvalue", "edge-of-stability"),
    )
