"""
The equilibrium copy number of transposable elements under excision and selection, against
the classic theory (see "Excision and selection: containing copy number" in the simulators
design note). ``DTWF_TE_mark_sim`` runs with no mutation or silencing, transposition rate
``u``, excision rate ``v``, and fitness ``exp(-a n - b n^2 / 2)`` of an individual with ``n``
competent copies. The theory predicts a mean copy number of about ``(u - v - a) / b`` if the
variance of copy number equals its mean (as for a Poisson distribution); more generally, at
equilibrium ``u - v = (a + b n) V / n``, so the prediction using the observed variance ``V``
is also given. After each chunk of generations, a row gives the mean and variance of the
number of competent copies per diploid individual, and that prediction.

Usage: python evaluation/theory/te_equilibrium.py [--diploids 200] [--gens 200] [--quick]
"""

import argparse
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import common  # noqa: F401 (puts this checkout's giglib first on the path)

from giglib.tools.simulation.transposable_elements_forward import DTWF_TE_mark_sim


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--diploids", type=int, default=200)
    parser.add_argument("--genome-length", type=int, default=20000)
    parser.add_argument("--gens", type=int, default=200)
    parser.add_argument("--chunk", type=int, default=10)
    parser.add_argument("-u", type=float, default=0.1, help="transposition rate")
    parser.add_argument("-v", type=float, default=0.02, help="excision rate")
    parser.add_argument("-a", type=float, default=0.0)
    parser.add_argument("-b", type=float, default=0.008)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--quick", action="store_true", help="a small, short run")
    args = parser.parse_args()
    if args.quick:
        args.diploids, args.gens = 20, 20
    if args.chunk < 1:
        parser.error("--chunk must be at least 1")
    if not 0 < args.b < math.inf:
        parser.error("-b must be positive and finite, for the predictions")
    u, v, a, b = args.u, args.v, args.a, args.b
    length = args.genome_length
    sim = DTWF_TE_mark_sim(
        30,
        [length // 4, 3 * length // 4],
        transposition_rate=u,
        excision_rate=v,
        mutation_rate=0,
        fitness=lambda n, *_: math.exp(-a * n - b * n * n / 2),  # (later versions also pass the genome length)
        min_chain_length=200,
        max_gap=5,
        simplify_interval=10,
        full_simplify_interval=50,
    )
    print(f"# prediction if the variance equals the mean: {(u - v - a) / b:.2f}")
    print("generation,mean,variance,prediction_from_variance")
    done = min(args.chunk, args.gens)
    sim.run(num_diploids=args.diploids, seq_lens=[length], gens=done, random_seed=args.seed)
    while True:
        copies = sim.copies
        counts = np.array([sum(len(copies[u]) for u in genomes) for genomes in sim.pop.values()])
        mean, variance = counts.mean(), counts.var()
        # u - v = (a + b n) V / n, so n = (u - v) n / (b V) - a / b
        prediction = (u - v) * mean / (b * variance) - a / b if variance > 0 else math.nan
        print(f"{done},{mean:.2f},{variance:.2f},{prediction:.2f}", flush=True)
        if done >= args.gens:
            break
        chunk = min(args.chunk, args.gens - done)
        sim.run_more(args.diploids, chunk)
        done += chunk


if __name__ == "__main__":
    main()
