"""Non-registered experiment shape; copy it to a pXX_*.py file here."""

from optimizer_arena.core import ExperimentResult


class ExperimentTemplate:
    problem_id = "PXX"

    def run(self, seed: int) -> ExperimentResult:
        raise NotImplementedError
