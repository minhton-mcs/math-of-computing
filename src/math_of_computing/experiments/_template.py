"""Non-registered experiment shape; copy it to a pXX_*.py file here."""

from math_of_computing.core import ExperimentResult


class ExperimentTemplate:
    problem_id = "PXX"

    def run(self, seed: int) -> ExperimentResult:
        raise NotImplementedError
