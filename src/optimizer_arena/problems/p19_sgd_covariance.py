"""P19 draft: stationary SGD covariance on a stochastic quadratic."""

from optimizer_arena.core import ProblemMetadata
from optimizer_arena.problems._problem_template import ProblemTemplate


class P19SGDCovariance(ProblemTemplate):
    metadata = ProblemMetadata(
        problem_id="P19",
        owner="E",
        kind="anchor",
        status="draft",
        title="Stationary SGD covariance via a discrete Lyapunov equation",
        dependency="WP A: Quadratic",
        optimizers=("sgd",),
        landscapes=("quadratic",),
        source="Lecturer PDF; Mandt, Hoffman, and Blei (2017)",
        invariant_names=("lyapunov-residual", "stationary-covariance"),
    )
