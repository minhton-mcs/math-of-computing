"""P06 draft: Adam first-moment bias correction."""

from optimizer_arena.core import ProblemMetadata
from optimizer_arena.problems._problem_template import ProblemTemplate


class P06AdamBias(ProblemTemplate):
    metadata = ProblemMetadata(
        problem_id="P06",
        owner="B",
        kind="anchor",
        status="draft",
        title="Adam first-moment bias correction",
        dependency="Independent",
        optimizers=("adam",),
        landscapes=("stationary-gradient-sequence",),
        source="Lecturer PDF; Kingma and Ba (2015), arXiv:1412.6980",
        invariant_names=("uncorrected-expectation", "bias-corrected-mean"),
    )
