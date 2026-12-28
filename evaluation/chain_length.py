"""
The cost of ``min_chain_length`` when placing crossovers by sampling
(:func:`giglib.tools.recombination.sample_crossover`, see the "Finding homology quickly"
design note), in genomes simulated backward with msprime, with microsatellites (as in the
``genome_length`` case of performance.py), converted to a GIG: for each chain length, the time,
stabs (and those that find no homology) and proposals per crossover, the fall-backs to listing
every allowed crossover, and how the blocks walked along the chain end (where the offset
between the genomes shifts, or where it continues, i.e. a lineage's iedge ends at a
recombination breakpoint). The counts come from wrapping the sampler's internal functions, so
the times include a little overhead.

Usage: python evaluation/chain_length.py [--size 10000] [--chains 1 10 20 100] [--reps 10]
(sizes in kb)
"""

import argparse
import time

import common  # noqa: F401 (puts this checkout's giglib first on the path)
import numpy as np

from giglib.tools import recombination


def simulate(size_kb, seed=1):
    """
    A forward simulator set up with 10 diploid founders simulated backward with msprime, with
    a microsatellite every 2 kb
    """
    from giglib.tools.simulation.microsatellites_backward import microsatellites_tree_sequence
    from giglib.tools.simulation.microsatellites_forward import DTWF_microsatellite_sim

    length = size_kb * 1000
    microsatellites = {x: 1 + i % 4 for i, x in enumerate(range(1000, length, 2000))}
    ts = microsatellites_tree_sequence(
        10,
        length,
        [(x, "N" * unit) for x, unit in microsatellites.items()],
        max_units=20,
        population_size=1e4,
        recombination_rate=1e-8,
        mutation_rate=1e-4,
        random_seed=seed,
    )
    sim = DTWF_microsatellite_sim([], mutation_rate=1e-4, min_chain_length=1000, max_gap=100, sample_crossovers=True)
    sim.run_from_tree_sequence(ts, microsatellites, 0, random_seed=seed)
    return sim


def count_calls(counts):
    """Wrap the sampler's internal functions, to count what each crossover does"""
    block_at = recombination._block_at
    allowed_break = recombination._allowed_break
    next_blocks = recombination._next_blocks
    allowed_crossovers = recombination.allowed_crossovers

    def counted_block_at(*args, **kwargs):
        result = block_at(*args, **kwargs)
        counts["stabs"] += 1
        block = result[0] if kwargs.get("return_empty_stretch") else result
        counts["empty_stabs"] += block is None
        return result

    def counted_allowed_break(*args):
        counts["proposals"] += 1
        return allowed_break(*args)

    def counted_next_blocks(tables, u, v, block, *args):
        for following in next_blocks(tables, u, v, block, *args):
            counts["walked"] += 1
            counts["walked_length"] += following.length
            if following.u.left - following.v.left == block.u.left - block.v.left:
                counts["same_offset"] += 1
            yield following

    def counted_allowed_crossovers(*args, **kwargs):
        counts["fallbacks"] += 1
        return allowed_crossovers(*args, **kwargs)

    recombination._block_at = counted_block_at
    recombination._allowed_break = counted_allowed_break
    recombination._next_blocks = counted_next_blocks
    recombination.allowed_crossovers = counted_allowed_crossovers


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=10_000, help="The genome length, in kb")
    parser.add_argument("--chains", type=int, nargs="+", default=[1, 10, 20, 100], help="min_chain_length, in kb")
    parser.add_argument("--reps", type=int, default=10, help="Crossovers per diploid, for each chain length")
    args = parser.parse_args()

    sim = simulate(args.size)
    pairs = list(sim.pop.values())
    counts = {}
    count_calls(counts)
    print(f"{args.size} kb, {len(pairs)} diploids, {args.reps} crossovers each")
    for chain_kb in args.chains:
        sim.min_chain_length = chain_kb * 1000
        sim.rng = np.random.default_rng(1)
        names = ("stabs", "empty_stabs", "proposals", "walked", "walked_length", "same_offset", "fallbacks")
        counts.update(dict.fromkeys(names, 0))
        start = time.perf_counter()
        not_found = 0  # (searches with no place for a crossover, which raised an error before #453)
        for _ in range(args.reps):
            for mum, dad in pairs:
                not_found += sim.find_crossover(mum, dad, sim.rng) is None
        n = args.reps * len(pairs)
        per_search = (time.perf_counter() - start) / n
        walked = max(counts["walked"], 1)
        print(
            f"min_chain_length {chain_kb:>4} kb: {per_search * 1000:7.2f} ms per search "
            f"({not_found} of {n} with no place for a crossover), "
            f"{counts['stabs'] / n:7.1f} stabs ({counts['empty_stabs'] / n:.1f} empty), "
            f"{counts['proposals'] / n:6.2f} proposals, "
            f"{counts['fallbacks']} fall-backs; blocks walked {counts['walked_length'] / walked:5.0f} bp on "
            f"average, {100 * counts['same_offset'] / walked:4.1f}% continuing the same offset"
        )


if __name__ == "__main__":
    main()
