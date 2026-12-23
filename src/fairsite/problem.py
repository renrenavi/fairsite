"""The problem: people in places, places in zones, and sites that reach places."""

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class CoverageProblem:
    """A maximal covering problem whose places belong to zones.

    reach:   sites x places, true where a site would cover a place.
    demand:  people (or any weight) at each place.
    zone:    integer label of the zone each place belongs to, from 0.
    covered: places that existing facilities already reach.
    """

    reach: sparse.csr_array
    demand: np.ndarray
    zone: np.ndarray
    covered: np.ndarray = None
    zone_demand: np.ndarray = field(init=False)

    def __post_init__(self):
        reach = sparse.csr_array(self.reach).astype(bool)
        demand = np.asarray(self.demand, float)
        zone = np.asarray(self.zone)
        covered = np.zeros(len(demand), bool) if self.covered is None else self.covered
        covered = np.asarray(covered, bool)
        if not reach.shape[1] == len(demand) == len(zone) == len(covered):
            raise ValueError("reach, demand, zone and covered describe different places")
        if (demand < 0).any() or not np.isfinite(demand).all():
            raise ValueError("demand must be finite and not negative")
        if not np.issubdtype(zone.dtype, np.integer) or zone.min() < 0:
            raise ValueError("zone must hold integers from 0")
        zone_demand = np.bincount(zone, weights=demand)
        if (zone_demand == 0).any():
            raise ValueError("every zone needs some demand")
        values = {
            "reach": reach,
            "demand": demand,
            "zone": zone,
            "covered": covered,
            "zone_demand": zone_demand,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    @property
    def n_sites(self):
        return self.reach.shape[0]

    def covered_by(self, sites):
        """Places reached by existing facilities or by any of the chosen sites."""
        sites = np.asarray(sites, int)
        if len(sites) == 0:
            return self.covered.copy()
        return self.covered | (self.reach[sites].sum(axis=0) > 0)

    def total_rate(self, sites):
        """Share of all demand that is covered."""
        return float(self.demand[self.covered_by(sites)].sum() / self.demand.sum())

    def zone_rates(self, sites):
        """Share of each zone's demand that is covered."""
        weights = self.demand * self.covered_by(sites)
        return np.bincount(self.zone, weights, len(self.zone_demand)) / self.zone_demand


def within_distance(sites_xy, places_xy, radius):
    """Reach matrix for sites that cover every place within a straight-line radius.

    For travel times, build your own sites x places matrix and pass that instead.
    """
    places = cKDTree(places_xy)
    hits = places.query_ball_point(np.asarray(sites_xy, float), radius)
    lengths = [len(h) for h in hits]
    rows = np.repeat(np.arange(len(hits)), lengths)
    columns = np.concatenate([np.asarray(h, int) for h in hits]) if sum(lengths) else []
    data = np.ones(len(rows), bool)
    return sparse.csr_array((data, (rows, columns)), shape=(len(hits), len(places_xy)))
