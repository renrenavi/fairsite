"""Where would six more hospitals help most, and what does fairness cost?"""

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import fairsite

HERE = Path(__file__).parent
RADIUS = 2000  # metres, straight line
TIME_LIMIT = 40  # seconds for each point
GAP = 0.01  # Stop once a solution is proven to be within 1% of the best.
SITE_GRID = 1000  # metres between candidate sites
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, PALE = "#191919", "#666666", "#e4e4e4", "#d6d6d6"


def load():
    cells = pd.read_csv(HERE / "population.csv")
    hospitals = pd.read_csv(HERE / "hospitals.csv")
    places = cells[["x", "y"]].to_numpy()
    # Candidate sites: one per square kilometre that has any residents.
    sites = np.unique(places // SITE_GRID * SITE_GRID + SITE_GRID / 2, axis=0)
    zone, names = pd.factorize(cells["zone"], sort=True)
    existing = fairsite.within_distance(hospitals[["x", "y"]], places, RADIUS)
    problem = fairsite.CoverageProblem(
        reach=fairsite.within_distance(sites, places, RADIUS),
        demand=cells["population"].to_numpy(),
        zone=zone,
        covered=existing.sum(axis=0) > 0,
    )
    return problem, places, sites, hospitals, list(names)


def draw(problem, places, sites, hospitals, points, path):
    figure, axes = plt.subplots(1, 3, figsize=(13, 5.2), width_ratios=[1, 1, 1.15])
    picks = [("Most people", points[0], BLUE), ("Fairest", points[-1], ORANGE)]
    for axis, (title, point, colour) in zip(axes[:2], picks, strict=True):
        chosen = list(point.solution.sites)
        axis.scatter(*places.T / 1000, s=3, c=PALE, marker="s", lw=0)
        axis.scatter(
            hospitals["x"] / 1000,
            hospitals["y"] / 1000,
            s=9,
            c=MUTED,
            lw=0,
            label="Existing hospital",
        )
        for x, y in sites[chosen] / 1000:
            axis.add_patch(plt.Circle((x, y), RADIUS / 1000, color=colour, alpha=0.2, lw=0))
        axis.scatter(
            *sites[chosen].T / 1000, s=70, c=colour, ec="white", lw=1.5, label="New site"
        )
        axis.set_aspect("equal")
        axis.axis("off")
        axis.set_title(
            f"{title}\n{point.solution.total_rate:.1%} covered, "
            f"worst-off municipality {point.solution.worst_rate:.0%}",
            fontsize=11,
            loc="left",
            color=INK,
        )
        axis.legend(frameon=False, loc="lower left", fontsize=8, labelcolor=MUTED)
    axis = axes[2]
    worst = [100 * p.solution.worst_rate for p in points]
    total = [100 * p.solution.total_rate for p in points]
    axis.plot(worst, total, color=MUTED, lw=2, zorder=1)
    colours = [BLUE] + [MUTED] * (len(points) - 2) + [ORANGE]
    axis.scatter(worst, total, s=70, c=colours, ec="white", lw=1.5, zorder=2)
    axis.annotate("Most people", (worst[0], total[0]), (8, 6), textcoords="offset points")
    axis.annotate(
        "Fairest", (worst[-1], total[-1]), (-2, 9), textcoords="offset points", ha="right"
    )
    axis.set_xlabel("People covered in the worst-off municipality (%)", color=MUTED)
    axis.set_ylabel("People covered in the whole valley (%)", color=MUTED)
    axis.set_title("What fairness costs", fontsize=11, loc="left", color=INK)
    axis.grid(color=GRID, lw=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED)
    axis.spines[:].set_color(GRID)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=140, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new", type=int, default=6)
    args = parser.parse_args()
    problem, places, sites, hospitals, names = load()

    print(f"{len(places):,} places, {len(sites):,} candidate sites")
    today = problem.zone_rates([])
    print(f"Today: {problem.total_rate([]):.1%} covered, worst zone {today.min():.0%}")

    start = time.perf_counter()
    quick = fairsite.greedy(problem, args.new)
    print(f"Greedy: {quick.total_rate:.2%} in {time.perf_counter() - start:.2f} s")

    start = time.perf_counter()
    points = fairsite.frontier(problem, args.new, steps=5, time_limit=TIME_LIMIT, gap=GAP)
    print(f"Frontier of {len(points)} solutions: {time.perf_counter() - start:.0f} s")

    rows = [
        {
            "floor": p.floor,
            "total_rate": p.solution.total_rate,
            "worst_rate": p.solution.worst_rate,
            "gini": fairsite.gini(p.solution.zone_rates),
            "proven_gap": p.solution.gap,
        }
        for p in points
    ]
    table = pd.DataFrame(rows).round(4)
    table.to_csv(HERE / "frontier.csv", index=False)
    print(table.to_string(index=False))
    rates = pd.DataFrame(
        {
            "municipality": names,
            "today": today,
            "most_people": points[0].solution.zone_rates,
            "fairest": points[-1].solution.zone_rates,
        }
    ).sort_values("today")
    rates.round(4).to_csv(HERE / "municipalities.csv", index=False)
    print(rates.head(8).round(2).to_string(index=False))
    draw(problem, places, sites, hospitals, points, HERE / "frontier.png")


if __name__ == "__main__":
    main()
