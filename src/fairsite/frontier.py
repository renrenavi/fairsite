"""The trade-off between total coverage and the worst-off zone."""

from dataclasses import dataclass

import numpy as np

from .solvers import Solution, fairest, most_covered

SLACK = 1e-6  # Keeps rounding from making an achievable floor infeasible.


@dataclass(frozen=True)
class Point:
    floor: float
    solution: Solution


def frontier(problem, n_new, steps=6, time_limit=60, gap=1e-4):
    """Most coverage at rising floors, from no floor to the fairest possible.

    Each point answers: if every zone must reach this rate, how many people can
    still be covered in total?
    """
    best_floor = fairest(problem, n_new, time_limit, gap).worst_rate
    floors = np.linspace(0, best_floor, steps)
    return [
        Point(
            float(floor),
            most_covered(problem, n_new, max(0.0, floor - SLACK), time_limit, gap),
        )
        for floor in floors
    ]
