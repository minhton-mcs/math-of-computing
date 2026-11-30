"""Runtime registry for experiment adapters."""

from math_of_computing.core import Experiment

_EXPERIMENTS: dict[str, Experiment] = {}


def _discover_modules() -> None:
    from math_of_computing.discovery import discover

    discover(("math_of_computing.experiments",))


def register_experiment(experiment: Experiment) -> None:
    if not isinstance(experiment, Experiment):
        raise TypeError("experiment must satisfy the Experiment interface")
    if experiment.problem_id in _EXPERIMENTS:
        raise ValueError(f"experiment already registered: {experiment.problem_id}")
    _EXPERIMENTS[experiment.problem_id] = experiment


def get_experiment(problem_id: str) -> Experiment:
    _discover_modules()
    try:
        return _EXPERIMENTS[problem_id]
    except KeyError as error:
        raise KeyError(f"no experiment registered for {problem_id}") from error


def iter_experiments() -> tuple[Experiment, ...]:
    _discover_modules()
    return tuple(_EXPERIMENTS[key] for key in sorted(_EXPERIMENTS))
