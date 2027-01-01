"""
The growth (or decline) of the number of competent copies of a transposable element with no
selection, against theory. A TE simulator runs with no silencing, transposition rate ``u``,
excision rate ``v`` and mutation rate ``mu`` per position. In each meiosis, each competent
copy that the child inherits makes a new copy with probability ``u`` and is excised with
probability ``v``; then each competent copy, new ones included, is left unmutated with
probability ``exp(-mu L)``, for an element of length ``L``. So with no selection the
expected number of competent copies per genome is multiplied by ``(1 + u - v) exp(-mu L)``
each generation: ``n_t = n_0 ((1 + u - v) exp(-mu L))^t``.

This assumes that a mutated copy stays dead, as in ``DTWF_TE_mark_sim`` (``--simulator
mark``). In ``DTWF_TE_sim`` (``--simulator repair``), dead copies are resurrectable: a
crossover within a copy at the same place in both parents' genomes, at least one of them
mutated, makes a competent copy again if the child inherits only unmutated pieces (e.g. the
mutated copy's unmutated part, and the rest from a competent copy), so copies should be a
little more numerous than predicted. Both
simulators also break copies, which the prediction leaves out: a new copy can land inside
another copy, and a crossover within a copy breaks it if the copy is missing from the other
genome or different in it. Either makes growth a little slower, but both are rare if the
copies are a small part of the genome, and ``min_chain_length`` is longer than the element.

Replicate simulations run in parallel (``--processes``, by default one per CPU, but no more
than the replicates). After each chunk of generations, a
row gives the mean number of competent copies per genome over all the replicates' genomes,
its standard error (from the spread of the replicates' means), and the prediction.

Usage: python evaluation/theory/te_growth.py [--replicates 20] [--gens 50] [-u 0.05] [-v 0.02]
    [--mu 0] [--simulator mark]
"""

import argparse
import multiprocessing
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import common  # noqa: F401 (puts this checkout's giglib first on the path)

from giglib.tools.simulation.transposable_elements_forward import DTWF_TE_mark_sim, DTWF_TE_sim

SIMULATORS = {"mark": DTWF_TE_mark_sim, "repair": DTWF_TE_sim}


def replicate(args, seed):
    """
    The mean number of competent copies per genome after each chunk of generations, in one
    simulation
    """
    founder_copies = [round(i * args.genome_length / args.copies) for i in range(args.copies)]
    sim = SIMULATORS[args.simulator](
        args.element_length,
        founder_copies,
        transposition_rate=args.u,
        excision_rate=args.v,
        mutation_rate=args.mu,
        min_chain_length=2 * args.element_length,
        max_gap=5,
        simplify_interval=10,
        full_simplify_interval=50,
    )
    means = []
    done = min(args.chunk, args.gens)
    sim.run(num_diploids=args.diploids, seq_lens=[args.genome_length], gens=done, random_seed=seed)
    while True:
        copies = sim.copies
        means.append(np.mean([len(copies[u]) for genomes in sim.pop.values() for u in genomes]))
        if done >= args.gens:
            return means
        chunk = min(args.chunk, args.gens - done)
        sim.run_more(args.diploids, chunk)
        done += chunk


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--replicates", type=int, default=20)
    parser.add_argument(
        "--processes", type=int, default=None, help="default: one per CPU, but no more than the replicates"
    )
    parser.add_argument("--diploids", type=int, default=100)
    parser.add_argument("--genome-length", type=int, default=100_000)
    parser.add_argument("--element-length", type=int, default=30)
    parser.add_argument("--copies", type=int, default=5, help="the founders' copies, all competent")
    parser.add_argument("--gens", type=int, default=50)
    parser.add_argument("--chunk", type=int, default=10)
    parser.add_argument("-u", type=float, default=0.05, help="transposition rate")
    parser.add_argument("-v", type=float, default=0.02, help="excision rate")
    parser.add_argument("--mu", type=float, default=0, help="mutation rate per position of the element")
    parser.add_argument(
        "--simulator",
        choices=SIMULATORS,
        default="mark",
        help="mark: DTWF_TE_mark_sim (dead copies stay dead); repair: DTWF_TE_sim (dead copies are resurrectable)",
    )
    parser.add_argument("--seed", type=int, default=1, help="the first replicate's seed")
    parser.add_argument("--quick", action="store_true", help="a small, short run")
    args = parser.parse_args()
    if args.quick:
        args.replicates, args.diploids, args.gens = 4, 20, 10
    if args.chunk < 1:
        parser.error("--chunk must be at least 1")
    if args.replicates < 1 or args.diploids < 1:
        parser.error("--replicates and --diploids must be at least 1")
    if not (0 <= args.u <= 1 and 0 <= args.v <= 1):  # (also rejects NaN)
        parser.error("-u and -v must be probabilities, between 0 and 1")
    if not (0 <= args.mu < np.inf):  # (also rejects NaN)
        parser.error("--mu must be finite and not negative")
    if args.processes is not None and args.processes < 1:
        parser.error("--processes must be at least 1")
    if args.gens < 0:
        parser.error("--gens must not be negative (0 reports the founders)")
    if args.processes is None:
        args.processes = min(multiprocessing.cpu_count(), args.replicates)
    seeds = range(args.seed, args.seed + args.replicates)
    with multiprocessing.Pool(args.processes) as pool:
        results = np.array(pool.starmap(replicate, [(args, seed) for seed in seeds]))
    generations = [min(args.chunk * (i + 1), args.gens) for i in range(results.shape[1])]
    print(
        f"# {SIMULATORS[args.simulator].__name__}: {args.replicates} replicates of {args.diploids} diploids, "
        f"u = {args.u}, v = {args.v}, mu = {args.mu}"
    )
    factor = (1 + args.u - args.v) * np.exp(-args.mu * args.element_length)
    print("generation,mean,standard_error,prediction")
    for t, column in zip(generations, results.T):
        standard_error = column.std(ddof=1) / np.sqrt(len(column)) if len(column) > 1 else np.nan
        prediction = args.copies * factor**t
        print(f"{t},{column.mean():.3f},{standard_error:.3f},{prediction:.3f}")


if __name__ == "__main__":
    main()
