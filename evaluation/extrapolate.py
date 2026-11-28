"""
Extrapolate the cost per meiosis of a forward simulation to a large population, from the
cases scaling_population (the cost against the population size N, over 20 generations) and
scaling_depth (the cost against the depth of the graph, for 100 genomes).

For each variant, and each part of the cost (the tables, crossovers and simplifying), the
cost is fitted as a power of N, and as a power of the depth (straight lines on log-log
scales), and the two are combined, assuming that they multiply:

    cost(N, depth) = cost(N, 20) * (depth / 20) ** depth_exponent

With periodic simplification, a large population at equilibrium has a graph about as deep
as the time to its most recent common ancestor, about 2N generations for N haploid
genomes, so the prediction is for that depth. This is a rough guide, for comparing parts and
variants, not a forecast: the fits use a small range of sizes, and the parts need not scale
independently.

    python evaluation/extrapolate.py evaluation/results/performance.csv --population 100000
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

PARTS = {"value": "total", "tables_us": "tables", "crossovers_us": "crossovers", "simplify_us": "simplify"}
DEPTH_IN_POPULATION_CASE = 20  # the generations simulated in scaling_population


def fastest(rows, case):
    """For each (variant, part), the fastest cost at each size, as {size: cost}"""
    costs = {}
    for row in rows:
        if row["case"] != case:
            continue
        for column, part in PARTS.items():
            if row.get(column):
                sizes = costs.setdefault((row["variant"], part), {})
                size, cost = int(row["size"]), float(row[column])
                sizes[size] = min(cost, sizes.get(size, math.inf))
    return costs


def power_fit(costs):
    """The exponent and constant of cost = constant * size ** exponent, by least squares"""
    sizes = sorted(costs)
    exponent, log_constant = np.polyfit(np.log(sizes), np.log([costs[s] for s in sizes]), 1)
    return exponent, math.exp(log_constant)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("csv", help="A CSV written by performance.py, with the scaling cases")
    p.add_argument("--population", type=int, default=100_000, help="The population size to extrapolate to")
    args = p.parse_args()
    rows = list(csv.DictReader(Path(args.csv).open()))
    by_population = fastest(rows, "scaling_population")
    by_depth = fastest(rows, "scaling_depth")
    if not by_population or not by_depth:
        p.error("The CSV needs the cases scaling_population and scaling_depth")

    n = args.population
    depth = 2 * n
    print(f"Extrapolated to N = {n} haploid genomes, at a depth of {depth} generations")
    print(f"{'variant':20} {'part':11} {'N exp':>6} {'depth exp':>9} {'us/meiosis':>11} {'s/generation':>13}")
    for (variant, part), costs in sorted(by_population.items()):
        if len(costs) < 2 or len(by_depth.get((variant, part), {})) < 2 or min(costs.values()) <= 0:
            continue
        n_exponent, constant = power_fit(costs)
        depth_exponent, _ = power_fit(by_depth[(variant, part)])
        cost = constant * n**n_exponent * (depth / DEPTH_IN_POPULATION_CASE) ** depth_exponent
        print(f"{variant:20} {part:11} {n_exponent:6.2f} {depth_exponent:9.2f} {cost:11.3g} {cost * n / 1e6:13.3g}")


if __name__ == "__main__":
    main()
