"""
The two simulators of transposable elements against each other (see "A simulator of
transposable elements" in the simulators design note), as dead copies accumulate:
``DTWF_TE_sim`` (repair by recombination), whose cache holds every unmutated piece of the
element, and ``DTWF_TE_mark_sim`` (once dead, always dead), whose cache holds only the
competent copies. Both run from the same founders, with the same parameters, in chunks of
generations. After each chunk, a row gives the mean time to plan a birth over the chunk, and
the part of it not spent placing the crossover (which the two share), i.e. finding the
competent copies, transposition, mutation and silencing, where they differ; the mean number of
entries in the cache per genome; and the mean numbers of competent copies and of positions of
the element (dead or alive) per genome. At the end, the time
to rebuild the cache from the GIG. The simulators simplify as they go (restricted
simplification every ``--simplify-interval`` generations, and full simplification every
``--full-simplify-interval`` generations and at the end of each chunk), as a real run would,
so that the cost of placing crossovers, which they share, doesn't grow with an unsimplified
graph.

Usage: python evaluation/te_simulators.py [--gens 100] [--chunk 10] [--quick]
"""

import argparse
import time

import common  # noqa: F401 (puts this checkout's giglib first on the path)
import numpy as np

from giglib.tools.simulation.transposable_elements import competent_copies, unmarked_copies
from giglib.tools.simulation.transposable_elements_forward import DTWF_TE_mark_sim, DTWF_TE_sim


def timed(cls):
    """
    A subclass of a simulator that adds up the time spent planning births, and placing
    their crossovers
    """

    class Timed(cls):
        plan_time = crossover_time = 0.0
        births = 0

        def plan_inheritance(self, *args):
            start = time.perf_counter()
            plan = super().plan_inheritance(*args)
            self.plan_time += time.perf_counter() - start
            self.births += 1
            return plan

        def crossover_segments(self, *args):
            start = time.perf_counter()
            result = super().crossover_segments(*args)
            self.crossover_time += time.perf_counter() - start
            return result

    Timed.__name__ = cls.__name__
    return Timed


def current_nodes(sim):
    return [u for nodes in sim.pop.values() for u in nodes]


def element_positions(gig, sim):
    """
    The mean number of positions per current genome that descend from the element (from
    competent and dead copies alike), traced down from the node of origin
    """
    current = set(current_nodes(sim))
    found = gig.trace_down(sim.origin_node, right=sim.element_length)
    total = sum(d.segment.right - d.segment.left for u, descents in found.items() if u in current for d in descents)
    return total / len(current)


def founder_starts(genome_length, element_length, num_copies):
    """
    The starts of ``num_copies`` copies, one in the middle of each of ``num_copies`` equal
    stretches of the genome (from 1000 to 19000 for 10 copies of a 300 bp element in 20 kb)
    """
    spacing = genome_length // num_copies
    if element_length > spacing - spacing // 2:
        raise ValueError(f"{num_copies} copies of {element_length} bp don't fit in {genome_length} bp")
    return [spacing // 2 + i * spacing for i in range(num_copies)]


def run(cls, rebuild, args):
    sim = timed(cls)(
        args.element_length,
        founder_starts(args.genome_length, args.element_length, args.founder_copies),
        transposition_rate=args.transposition_rate,
        mutation_rate=args.mutation_rate,
        silencing_rate=args.silencing_rate,
        min_chain_length=args.min_chain_length,
        max_gap=args.max_gap,
        simplify_interval=args.simplify_interval,
        full_simplify_interval=args.full_simplify_interval,
    )
    gig = sim.run(num_diploids=args.diploids, seq_lens=[args.genome_length], gens=0, random_seed=args.seed)
    done = 0
    while done < args.gens:
        sim.plan_time, sim.crossover_time, sim.births = 0.0, 0.0, 0
        gens = min(args.chunk, args.gens - done)
        gig = sim.run_more(args.diploids, gens)
        done += gens
        current = current_nodes(sim)
        print(
            f"{cls.__name__},{done},{1e3 * sim.plan_time / sim.births:.3f},"
            f"{1e3 * (sim.plan_time - sim.crossover_time) / sim.births:.3f},"
            f"{np.mean([len(sim._cache[u]) for u in current]):.1f},"
            f"{np.mean([len(c) for c in sim.copies.values()]):.2f},"
            f"{element_positions(gig, sim):.0f},"
            f"{np.mean([gig.sequence_length(u) for u in current]):.0f}",
            flush=True,
        )
    start = time.perf_counter()
    assert rebuild(gig, nodes=current_nodes(sim)) == sim.copies
    rebuild_time = time.perf_counter() - start
    print(f"# {cls.__name__}: rebuild {rebuild_time:.3f} s ({len(gig.nodes)} nodes, {len(gig.iedges)} iedges)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gens", type=int, default=100)
    parser.add_argument("--chunk", type=int, default=10)
    parser.add_argument("--diploids", type=int, default=50)
    parser.add_argument("--genome-length", type=int, default=20_000)
    parser.add_argument("--element-length", type=int, default=300)
    parser.add_argument("--founder-copies", type=int, default=10)
    parser.add_argument("--transposition-rate", type=float, default=0.05)
    parser.add_argument("--mutation-rate", type=float, default=1e-4)
    parser.add_argument("--silencing-rate", type=float, default=0.01)
    parser.add_argument("--min-chain-length", type=int, default=500)
    parser.add_argument("--max-gap", type=int, default=50)
    parser.add_argument("--simplify-interval", type=int, default=10)
    parser.add_argument("--full-simplify-interval", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--quick", action="store_true", help="20 generations of 10 diploids")
    args = parser.parse_args()
    if args.quick:
        args.gens, args.chunk, args.diploids = 20, 10, 10
    print(
        "simulator,generations,ms_per_birth,ms_per_birth_without_crossover,cache_entries_per_genome,competent_copies_per_genome,"
        "element_positions_per_genome,genome_length"
    )
    run(DTWF_TE_sim, competent_copies, args)
    run(DTWF_TE_mark_sim, unmarked_copies, args)


if __name__ == "__main__":
    main()
