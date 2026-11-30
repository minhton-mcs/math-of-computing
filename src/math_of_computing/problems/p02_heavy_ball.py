"""P02 draft: Polyak heavy-ball parameters and rate."""

from math_of_computing.core import ProblemMetadata
from math_of_computing.problems._problem_template import ProblemTemplate


class P02HeavyBall(ProblemTemplate):
    metadata = ProblemMetadata(
        problem_id="P02",
        owner="A",
        kind="anchor",
        status="draft",
        title="Polyak heavy-ball parameters and asymptotic rate",
        dependency="Independent",
        optimizers=("heavy-ball",),
        landscapes=("quadratic",),
        source="Lecturer PDF; Polyak (1964), doi:10.1016/0041-5553(64)90137-5",
        invariant_names=("polyak-parameters", "asymptotic-rate"),
    )
