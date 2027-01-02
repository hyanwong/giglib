"""
The equilibrium copy number of transposable elements under excision and selection, against
theory (see "Excision and selection: containing copy number" in the simulators design note).
``DTWF_TE_mark_sim`` runs with no mutation, transposition rate ``u``, excision rate ``v``,
silencing rate ``s`` (``--silencing``, default 0), and fitness ``exp(-a n - b n^2 / 2)`` of an
individual with ``n`` competent copies.

Two predictions are given. The classic formula, ``(u - v - a) / b``, assumes that the variance
of copy number equals its mean (as for a Poisson distribution), with weak selection and small
rates. The exact equilibrium of unlinked copies (from ``te_theory.py``) makes no such
approximation (and includes silencing, as each copy's chance of surviving, ``1 - s``): it
applies with ``--focal-share 0``, when each new copy goes into the pool of
unlinked copies (see "The rest of the genome: unlinked copies" in the design note), where the
founders' copies are too, so nothing is linked. On the focal chromosome, linkage adds to the
variance, so the mean is lower.

Replicate simulations run in parallel (``--processes``, by default one per CPU, but no more
than the replicates). After each chunk of generations, a row gives the mean and variance of
the number of competent copies per diploid individual, averaged over the replicates, and the
exact mean for unlinked copies in that generation, as they approach equilibrium. Then
each replicate's rows after ``--burn-in`` generations are averaged, and the mean of those
averages over replicates is given with its standard error (from their spread), as copy
number drifts around its equilibrium, more slowly the smaller ``u - v``.

Usage: python evaluation/theory/te_equilibrium.py [--replicates 16] [--diploids 200] [--gens 200]
    [--burn-in 50] [--focal-share 1] [--quick]
"""

import argparse
import math
import multiprocessing
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import common  # noqa: F401 (puts this checkout's giglib first on the path)
import te_theory

from giglib.tools.simulation.transposable_elements_forward import DTWF_TE_mark_sim


def replicate(args, seed):
    """
    The mean and variance of copy number per diploid after each chunk of generations, in one
    simulation
    """
    u, v, a, b = args.u, args.v, args.a, args.b
    length = args.genome_length
    # The founders' two copies, on the focal chromosome, or in the pool if no new copy lands there
    founder_copies, pool_copies = [length // 4, 3 * length // 4], 0
    if args.focal_share == 0:
        founder_copies, pool_copies = [], len(founder_copies)
    sim = DTWF_TE_mark_sim(
        30,
        founder_copies,
        pool_copies=pool_copies,
        focal_share=args.focal_share,
        transposition_rate=u,
        excision_rate=v,
        mutation_rate=0,
        silencing_rate=args.silencing,
        fitness=lambda n, *_: math.exp(-a * n - b * n * n / 2),
        min_chain_length=200,
        max_gap=5,
        simplify_interval=10,
        full_simplify_interval=50,
    )
    rows = []
    done = min(args.chunk, args.gens)
    sim.run(num_diploids=args.diploids, seq_lens=[length], gens=done, random_seed=seed)
    while True:
        copies, pool = sim.copies, sim.pool
        counts = np.array([sum(len(copies[u]) + pool[u] for u in genomes) for genomes in sim.pop.values()])
        rows.append((done, counts.mean(), counts.var()))
        if done >= args.gens:
            return rows
        chunk = min(args.chunk, args.gens - done)
        sim.run_more(args.diploids, chunk)
        done += chunk


def standard_error(values):
    return values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else math.nan


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--replicates", type=int, default=16)
    parser.add_argument(
        "--processes", type=int, default=None, help="default: one per CPU, but no more than the replicates"
    )
    parser.add_argument("--diploids", type=int, default=200)
    parser.add_argument("--genome-length", type=int, default=20000)
    parser.add_argument("--gens", type=int, default=200)
    parser.add_argument("--chunk", type=int, default=10)
    parser.add_argument("--burn-in", type=int, default=50, help="generations left out of the averages")
    parser.add_argument("-u", type=float, default=0.1, help="transposition rate")
    parser.add_argument("-v", type=float, default=0.02, help="excision rate")
    parser.add_argument("-a", type=float, default=0.0)
    parser.add_argument("-b", type=float, default=0.008)
    parser.add_argument("--silencing", type=float, default=0, help="silencing rate")
    parser.add_argument("--max-copies", type=int, default=400, help="the largest copy number in the exact predictions")
    parser.add_argument(
        "--focal-share", type=float, default=1, help="the chance a new copy lands on the focal chromosome"
    )
    parser.add_argument("--seed", type=int, default=1, help="the first replicate's seed")
    parser.add_argument("--quick", action="store_true", help="a small, short run")
    args = parser.parse_args()
    if args.quick:
        args.replicates, args.diploids, args.gens, args.burn_in = 2, 20, 20, 10
    if args.chunk < 1:
        parser.error("--chunk must be at least 1")
    if args.replicates < 1 or args.diploids < 1:
        parser.error("--replicates and --diploids must be at least 1")
    if not 0 <= args.burn_in < args.gens:
        parser.error("--burn-in must be at least 0, and less than --gens")
    if not 0 < args.b < math.inf:
        parser.error("-b must be positive and finite, for the predictions")
    if args.processes is not None and args.processes < 1:
        parser.error("--processes must be at least 1")
    if args.processes is None:
        args.processes = min(multiprocessing.cpu_count(), args.replicates)
    u, v, a, b = args.u, args.v, args.a, args.b
    survival = 1 - args.silencing
    exact_mean, exact_variance = te_theory.exact_equilibrium(u, v, a, b, survival=survival, max_copies=args.max_copies)
    # (the founders have two copies in each genome)
    exact_means = te_theory.exact_means(
        u, v, a, b, start=4, gens=args.gens, survival=survival, max_copies=args.max_copies
    )
    seeds = range(args.seed, args.seed + args.replicates)
    with multiprocessing.Pool(args.processes) as pool:
        results = np.array(pool.starmap(replicate, [(args, seed) for seed in seeds]))  # replicate, row, column
    print(
        f"# {args.replicates} replicates of {args.diploids} diploids, u = {u}, v = {v}, a = {a}, b = {b}, "
        f"silencing {args.silencing}, focal share {args.focal_share}"
    )
    print(f"# the classic formula, if the variance equals the mean: {(u - v - a) / b:.3f}")
    print(
        f"# exact for unlinked copies: mean {exact_mean:.3f}, variance {exact_variance:.3f}, "
        f"variance/mean {exact_variance / exact_mean:.3f}"
    )
    print("generation,mean,variance,variance_over_mean,exact_mean_if_unlinked")
    for done, mean, variance in results.mean(axis=0):
        print(f"{int(done)},{mean:.2f},{variance:.2f},{variance / mean:.3f},{exact_means[int(done)]:.2f}")
    settled = results[0, :, 0] > args.burn_in
    means = results[:, settled, 1].mean(axis=1)
    ratios = (results[:, settled, 2] / results[:, settled, 1]).mean(axis=1)
    expected = np.mean([exact_means[int(done)] for done in results[0, settled, 0]])
    print(
        f"# after generation {args.burn_in}: mean {means.mean():.3f} ± {standard_error(means):.3f} "
        f"(exact for unlinked copies over the same generations: {expected:.3f}), "
        f"variance/mean {ratios.mean():.3f} ± {standard_error(ratios):.3f}"
    )


if __name__ == "__main__":
    main()
