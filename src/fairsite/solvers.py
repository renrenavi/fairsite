"""Three ways to choose sites.

greedy        adds the best next site, again and again. Fast, not always optimal.
most_covered  covers the most demand, with an optional minimum rate for every zone.
fairest       makes the worst-off zone as well covered as possible.

The last two are integer programs solved by HiGHS, and report the proven gap to
the best possible answer.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp


class Infeasible(ValueError):
    """No choice of sites meets the constraints."""


@dataclass(frozen=True)
class Solution:
    sites: tuple
    total_rate: float
    zone_rates: np.ndarray
    gap: float = None  # Relative gap to the proven bound; None when nothing is proven.

    @property
    def worst_rate(self):
        return float(self.zone_rates.min())


def _solution(problem, sites, gap=None):
    sites = tuple(int(s) for s in sorted(sites))
    return Solution(sites, problem.total_rate(sites), problem.zone_rates(sites), gap)


def greedy(problem, n_new):
    """Add the site with the largest gain, n_new times.

    Covered demand is submodular, so this reaches at least 1 - 1/e (63%) of the
    best possible gain. In practice it is usually much closer.
    """
    left = problem.demand * ~problem.covered
    sites = []
    for _ in range(n_new):
        gains = problem.reach @ left
        best = int(np.argmax(gains))
        if gains[best] <= 0:
            break
        sites.append(best)
        left[problem.reach[[best]].indices] = 0
    return _solution(problem, sites)


def useful_sites(reach):
    """Drop sites that reach nothing beyond what another single site reaches.

    Swapping such a site for the one that contains it never uncovers a place, so
    some best answer always survives. Of identical sites, the first is kept.
    """
    reach = sparse.csr_array(reach).astype(np.int32)
    size = np.asarray(reach.sum(axis=1)).ravel()
    shared = (reach @ reach.T).tocoo()
    i, j = shared.row, shared.col
    inside = (shared.data == size[i]) & (i != j) & ((size[j] > size[i]) | (j < i))
    keep = size > 0
    keep[i[inside]] = False
    return np.flatnonzero(keep)


class _Model:
    """Variables: one binary per site, one 0-1 share per open place, one floor.

    Two exact reductions come first. Sites contained in another site are dropped.
    Places reached by exactly the same sites, in the same zone, always share the
    same fate, so they are merged.
    """

    def __init__(self, problem, n_new):
        if not 0 <= n_new <= problem.n_sites:
            raise ValueError("n_new must lie between 0 and the number of sites")
        self.problem, self.n_new = problem, n_new
        n_zones = len(problem.zone_demand)
        reached = problem.reach.sum(axis=0) > 0
        places = np.flatnonzero(~problem.covered & reached & (problem.demand > 0))
        self.sites = useful_sites(problem.reach[:, places])
        columns = problem.reach[self.sites][:, places].tocsc()
        columns.sort_indices()
        groups = {}
        for i, place in enumerate(places):
            who = columns.indices[columns.indptr[i] : columns.indptr[i + 1]].tobytes()
            groups.setdefault((problem.zone[place], who), []).append(i)
        members = list(groups.values())
        first = [m[0] for m in members]
        self.weight = np.array([problem.demand[places[m]].sum() for m in members])
        zone = problem.zone[places[first]]
        self.n_places = len(members)
        self.size = len(self.sites) + self.n_places + 1

        open_by_site = columns[:, first].T.astype(float)
        identity = sparse.eye_array(self.n_places)
        floor = sparse.csr_array((self.n_places, 1))
        # A place counts as covered only if one of its sites is open.
        self.link = sparse.hstack([-open_by_site, identity, floor], format="csr")
        # Covered share of each zone, minus the floor.
        share = sparse.csr_array(
            (self.weight / problem.zone_demand[zone], (zone, np.arange(self.n_places))),
            shape=(n_zones, self.n_places),
        )
        no_sites = sparse.csr_array((n_zones, len(self.sites)))
        self.zones = sparse.hstack([no_sites, share, -np.ones((n_zones, 1))], format="csr")
        self.already = problem.zone_rates([])

    def solve(self, objective, min_rate, time_limit, gap):
        n_sites = len(self.sites)
        budget = np.zeros((1, self.size))
        budget[0, :n_sites] = 1
        lower, upper = np.zeros(self.size), np.ones(self.size)
        lower[-1] = min_rate
        result = milp(
            -objective,
            integrality=np.r_[np.ones(n_sites), np.zeros(self.n_places + 1)],
            bounds=Bounds(lower, upper),
            constraints=[
                LinearConstraint(self.link, ub=0),
                LinearConstraint(self.zones, lb=-self.already),
                LinearConstraint(budget, ub=self.n_new),
            ],
            options={"time_limit": time_limit, "mip_rel_gap": gap},
        )
        if result.status == 2:
            raise Infeasible(f"no {self.n_new} sites give every zone {min_rate:.1%}")
        if result.x is None:
            raise TimeoutError(f"no solution within {time_limit} s: {result.message}")
        sites = self.sites[result.x[:n_sites] > 0.5]
        return sites, -result.fun, -result.mip_dual_bound


def _relative_gap(value, bound):
    return max(0.0, (bound - value) / bound) if bound > 0 else 0.0


def most_covered(problem, n_new, min_rate=0.0, time_limit=60, gap=1e-4):
    """Cover the most demand while every zone reaches at least min_rate."""
    model = _Model(problem, n_new)
    total = problem.demand.sum()
    objective = np.r_[np.zeros(len(model.sites)), model.weight / total, 0]
    sites, _, bound = model.solve(objective, min_rate, time_limit, gap)
    already = problem.total_rate([])
    solution = _solution(problem, sites)
    proven = _relative_gap(solution.total_rate, already + bound)
    return _solution(problem, sites, proven)


def fairest(problem, n_new, time_limit=60, gap=1e-4):
    """Raise the coverage rate of the worst-off zone as far as possible.

    Many choices can tie on the worst-off zone. Follow up with
    ``most_covered(problem, n_new, min_rate=solution.worst_rate)`` to pick the one
    among them that covers the most people.
    """
    model = _Model(problem, n_new)
    objective = np.r_[np.zeros(model.size - 1), 1]
    sites, _, bound = model.solve(objective, 0.0, time_limit, gap)
    solution = _solution(problem, sites)
    return _solution(problem, sites, _relative_gap(solution.worst_rate, bound))
