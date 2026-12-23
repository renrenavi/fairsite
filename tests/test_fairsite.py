from itertools import combinations

import numpy as np
import pytest

import fairsite
from fairsite.solvers import _Model, useful_sites


def random_problem(seed, n_sites=9, n_places=40, n_zones=4):
    rng = np.random.default_rng(seed)
    zone = np.r_[np.arange(n_zones), rng.integers(0, n_zones, n_places - n_zones)]
    return fairsite.CoverageProblem(
        reach=fairsite.within_distance(
            rng.uniform(0, 10, (n_sites, 2)), rng.uniform(0, 10, (n_places, 2)), 2.5
        ),
        demand=rng.integers(1, 100, n_places),
        zone=zone,
        covered=rng.random(n_places) < 0.1,
    )


def every_choice(problem, n_new):
    return [list(c) for c in combinations(range(problem.n_sites), n_new)]


@pytest.mark.parametrize("seed", range(12))
def test_exact_solvers_match_brute_force(seed):
    problem = random_problem(seed)
    choices = every_choice(problem, 3)
    best_total = max(problem.total_rate(c) for c in choices)
    best_floor = max(problem.zone_rates(c).min() for c in choices)

    most = fairsite.most_covered(problem, 3)
    fair = fairsite.fairest(problem, 3)
    assert most.total_rate == pytest.approx(best_total)
    assert fair.worst_rate == pytest.approx(best_floor)
    assert most.gap <= 1e-4 and fair.gap <= 1e-4


@pytest.mark.parametrize("seed", range(12))
def test_floor_is_respected_at_the_best_price(seed):
    problem = random_problem(seed)
    choices = every_choice(problem, 4)
    floor = 0.7 * max(problem.zone_rates(c).min() for c in choices)
    best = max(
        problem.total_rate(c) for c in choices if problem.zone_rates(c).min() >= floor
    )
    solution = fairsite.most_covered(problem, 4, min_rate=floor)
    assert solution.worst_rate >= floor - 1e-6
    assert solution.total_rate == pytest.approx(best)


@pytest.mark.parametrize("seed", range(12))
def test_greedy_keeps_its_guarantee(seed):
    problem = random_problem(seed)
    start = problem.total_rate([])
    best = fairsite.most_covered(problem, 3).total_rate - start
    gain = fairsite.greedy(problem, 3).total_rate - start
    assert (1 - 1 / np.e) * best - 1e-9 <= gain <= best + 1e-9


def test_greedy_can_be_beaten():
    # Site 0 looks best alone, but sites 1 and 2 together cover everything.
    reach = np.array([[0, 1, 1, 1, 1, 0], [1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1]])
    problem = fairsite.CoverageProblem(reach, np.ones(6), np.zeros(6, int))
    assert fairsite.greedy(problem, 2).total_rate == pytest.approx(5 / 6)
    assert fairsite.most_covered(problem, 2).sites == (1, 2)


def test_frontier_trades_coverage_for_fairness():
    points = fairsite.frontier(random_problem(3), 3, steps=4)
    totals = [p.solution.total_rate for p in points]
    assert all(a >= b - 1e-6 for a, b in zip(totals, totals[1:], strict=False))
    assert all(p.solution.worst_rate >= p.floor - 2e-6 for p in points)


def test_impossible_floor_is_reported():
    problem = fairsite.CoverageProblem(np.array([[1, 0]]), [1, 1], np.array([0, 1]))
    with pytest.raises(fairsite.Infeasible):
        fairsite.most_covered(problem, 1, min_rate=0.5)


def test_merging_places_keeps_all_demand():
    reach = np.array([[1, 1, 1, 0, 0], [0, 0, 1, 1, 0]])
    zone = np.array([0, 0, 0, 1, 1])
    model = _Model(fairsite.CoverageProblem(reach, [5, 7, 11, 13, 17], zone), 1)
    # Places 0 and 1 merge. Place 4 is out of reach, so it is left out.
    assert sorted(model.weight) == [11, 12, 13]


def test_contained_and_duplicate_sites_are_dropped():
    reach = np.array([[1, 1, 0], [1, 0, 0], [1, 1, 0], [0, 1, 1], [0, 0, 0]])
    assert useful_sites(reach).tolist() == [0, 3]


def test_no_new_sites_changes_nothing():
    problem = random_problem(0)
    assert fairsite.most_covered(problem, 0).total_rate == problem.total_rate([])


def test_gini():
    assert fairsite.gini([0.4, 0.4, 0.4]) == pytest.approx(0)
    assert fairsite.gini([0, 0, 0, 1]) == pytest.approx(0.75)
    assert fairsite.gini([0, 0]) == 0


def test_bad_input_is_rejected():
    with pytest.raises(ValueError, match="different places"):
        fairsite.CoverageProblem(np.ones((1, 2)), [1, 1, 1], np.zeros(3, int))
    with pytest.raises(ValueError, match="every zone"):
        fairsite.CoverageProblem(np.ones((1, 2)), [1, 1], np.array([0, 2]))
