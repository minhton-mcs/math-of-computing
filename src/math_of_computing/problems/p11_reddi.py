"""P11 draft: Adam failure and AMSGrad remedy on the Reddi sequence."""

from math_of_computing.core import ProblemMetadata
from math_of_computing.problems._problem_template import ProblemTemplate


class P11Reddi(ProblemTemplate):
    metadata = ProblemMetadata(
        problem_id="P11",
        owner="C",
        kind="anchor",
        status="draft",
        title="Adam non-convergence and the AMSGrad remedy",
        dependency="WP B: Adam",
        optimizers=("adam", "amsgrad"),
        landscapes=("reddi-online",),
        source="Lecturer PDF; Reddi, Kale, and Kumar (2018)",
        invariant_names=("adam-drift", "amsgrad-remedy"),
    )
