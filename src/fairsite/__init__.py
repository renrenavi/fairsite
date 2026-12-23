"""Choose sites that reach many people without leaving any district behind."""

from .frontier import Point, frontier
from .metrics import gini
from .problem import CoverageProblem, within_distance
from .solvers import Infeasible, Solution, fairest, greedy, most_covered

__all__ = [
    "CoverageProblem",
    "Infeasible",
    "Point",
    "Solution",
    "fairest",
    "frontier",
    "gini",
    "greedy",
    "most_covered",
    "within_distance",
]
