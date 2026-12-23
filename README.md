# fairsite

A small Python package for choosing where to put clinics, chargers, schools or any other facility. It answers two questions at once: how many people can we reach, and who gets left out?

![Two plans for six new hospitals and the trade-off between them](examples/kathmandu_hospitals/frontier.png)

## Example: six more hospitals for the Kathmandu Valley

About 88% of people live within 2 km of a mapped hospital, but three rural municipalities in the south have none in reach. Six new sites could go two very different ways:

| Plan | Covered in the whole valley | Covered in the worst-off municipality | Gini across municipalities |
| --- | ---: | ---: | ---: |
| Today | 87.9% | 0% | 0.30 |
| Most people | **93.5%** | 0% | 0.25 |
| Fairest | 89.0% | **42%** | 0.17 |

Reaching the most people puts all six sites around the city and leaves those three municipalities at zero. The fairest plan lifts every municipality to at least 42%, and gives up 4.5 points of total coverage to do it. Both plans are proven optimal. Two of the plans between them on the curve are proven to be within 1.6% of the best.

This is a demonstration, not planning advice. See the limits below.

## Use it

```python
import numpy as np
import fairsite

rng = np.random.default_rng(0)
people = rng.uniform(0, 10, (500, 2))  # where people live
candidates = rng.uniform(0, 10, (60, 2))  # where a site could go

problem = fairsite.CoverageProblem(
    reach=fairsite.within_distance(candidates, people, radius=1.5),
    demand=rng.integers(1, 100, 500),  # people at each place
    zone=(people[:, 0] // 2.5).astype(int),  # district of each place
)

most = fairsite.most_covered(problem, n_new=5)
fair = fairsite.fairest(problem, n_new=5)
print(most.total_rate, most.worst_rate, most.gap)
print(fair.total_rate, fair.worst_rate, fair.gap)
```

| Function | What it does |
| --- | --- |
| `greedy` | Adds the best next site, one at a time. Instant, and guaranteed at least 63% of the best possible gain. |
| `most_covered` | Covers the most demand. `min_rate` sets a floor for every zone. |
| `fairest` | Makes the worst-off zone as well covered as possible. |
| `frontier` | Solves `most_covered` at rising floors to show what fairness costs. |

`within_distance` uses straight lines. For travel times, pass your own sites × places matrix as `reach`.

## How it works

The two exact methods are integer programs, solved with HiGHS through SciPy. Each answer comes with a `gap`: how far it could still be from the best possible one. A gap of 0 means proven optimal.

Two reductions make the programs smaller without changing the answer:

- **Contained sites are dropped.** If one site reaches everything another does, the second is never needed. In the example, 908 candidates become 605.
- **Identical places are merged.** Places in the same zone that are reached by the same sites always share the same fate.

The tests compare both exact methods with brute force on random problems, and check the greedy guarantee.

**Is greedy good enough?** For total coverage here, yes. It finds the optimum for 6 new sites, and comes within 0.1 points for 10 and 20. It has no notion of fairness, though, so it cannot find the plan on the right.

## Install and run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,example]"
pytest
python examples/kathmandu_hospitals/run.py   # about 90 seconds
```

`prepare_data.py` rebuilds the example's data from its sources.

## Limits of the example

- **The hospital list is incomplete and imperfect.** It holds places in Overture Maps with "hospital" in their name, and mixes large hospitals with small ones. Health posts are missing, and they matter most in the rural south.
- **Two kilometres in a straight line is not a journey.** Hills and roads make a big difference here.
- **The population map overstates the valley's total** (5.6 million, against roughly 3 million in the census). Only shares are reported, but they still depend on how it spreads people.
- The worst-off zone is only one idea of fairness. It gives a small rural municipality the same say as a city.

## Relation to my thesis

My [MSc thesis](https://github.com/renrenavi/MSc_Thesis) placed EV chargers with NSGA-II, a search method that handles complicated goals but cannot prove how good its answers are. This package takes a simpler version of the problem and solves it exactly.

## Data and licence

Code: MIT. Population: [High Resolution Settlement Layer](https://registry.opendata.aws/dataforgood-fb-hrsl/) by Meta and CIESIN, CC BY 4.0. Hospitals: [Overture Maps](https://docs.overturemaps.org/attribution/) places, CDLA Permissive 2.0. Municipality boundaries: Overture Maps divisions, © OpenStreetMap contributors, ODbL.
