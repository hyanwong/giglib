"""
The accuracy and speed of searching for homology from a guess
(:meth:`giglib.Tables.find_homology_block`, see the "Finding homology quickly" design
note), in genomes simulated backward with msprime, with microsatellites (as in the
``genome_length`` case of performance.py), converted to a GIG: the alignment coordinates of
the tree sequence give the true allelic homologue of every position, so each answer, and
positions across each block found, can be checked exactly.

Usage: python evaluation/two_point.py [--sizes 1000 5000] [--queries 200] [--pairs 5]
(sizes in kb)
"""

import argparse
import collections
import time

import common  # noqa: F401 (puts this checkout's giglib first on the path)
import numpy as np

from giglib.tools import indels


def simulate(size_kb, seed=1):
    """
    A GIG of 10 diploids simulated backward with msprime, with a microsatellite every 2 kb,
    and the gaps of each sample in the alignment coordinates (to give the true homology)
    """
    from giglib.tools.simulation.microsatellites_backward import microsatellites_tree_sequence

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
    expanded_ts, _ = indels._expand_microsatellites(ts, microsatellites)
    gig = indels.from_tree_sequence(ts, microsatellites=microsatellites)
    gaps = {int(u): [] for u in expanded_ts.samples()}
    for variant in expanded_ts.variants():
        position = int(variant.site.position)
        for u, genotype in zip(gaps, variant.genotypes):
            allele = variant.alleles[genotype]
            gaps[u].extend(position + j for j, char in enumerate(allele) if char == "-")
    return gig, {u: np.array(g, dtype=np.int64) for u, g in gaps.items()}


def true_homologue(gaps, u, x, v):
    """
    The position of v at the same alignment coordinate as position x of u, or None if v
    has a gap there
    """
    gu, gv = gaps[u], gaps[v]
    # The x-th coordinate at which u has no gap
    coordinate = x + int(np.searchsorted(gu - np.arange(len(gu)), x, side="right"))
    i = int(np.searchsorted(gv, coordinate))
    if i < len(gv) and gv[i] == coordinate:
        return None
    return coordinate - i


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sizes", type=int, nargs="+", default=[1000, 5000])
    p.add_argument("--queries", type=int, default=200)
    p.add_argument("--pairs", type=int, default=5)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    for size in args.sizes:
        start = time.perf_counter()
        gig, gaps = simulate(size, args.seed)
        tables = gig.tables
        print(f"size {size} kb: simulated and converted in {time.perf_counter() - start:.1f} s")
        samples = sorted(gaps)
        for guess_name in ["proportional", "true+100", "true+10000"]:
            results = collections.Counter()
            seconds, lineage_lengths, block_lengths = [], [], []
            for _ in range(args.pairs):
                u, v = (int(s) for s in rng.choice(samples, 2, replace=False))
                length_u, length_v = gig.sequence_length(u), gig.sequence_length(v)
                for x in rng.integers(0, length_u, args.queries).tolist():
                    truth = true_homologue(gaps, u, x, v)
                    if guess_name == "proportional":
                        guess = x * length_v // length_u
                    else:
                        reference = truth if truth is not None else x * length_v // length_u
                        guess = reference + int(guess_name.split("+")[1]) * int(rng.choice([-1, 1]))
                    guess = min(max(guess, 0), length_v - 1)
                    t = time.perf_counter()
                    block = tables.find_homology_block(u, v, x, guess=guess)
                    seconds.append(time.perf_counter() - t)
                    lineage_lengths.append(len(tables.lineage(u, x)))
                    found = None if block is None else block.map.position(x)
                    if truth is None:
                        results["no truth (gap in v)" + (", none found" if found is None else ", found one")] += 1
                    elif found == truth:
                        results["correct"] += 1
                    elif found is None:
                        results["not found"] += 1
                    else:
                        results["wrong"] += 1
                    if block is not None:
                        block_lengths.append(block.length)
                        # Check positions across the block against the truth
                        for z in np.linspace(block.u.left, block.u.right - 1, 5).astype(int).tolist():
                            if true_homologue(gaps, u, z, v) != block.map.position(z):
                                results["block wrong somewhere"] += 1
                                break
            print(
                f"  guess {guess_name}: {dict(results)}; nodes on a lineage mean {np.mean(lineage_lengths):.1f}; "
                f"ms per query mean {1000 * np.mean(seconds):.3f}, max {1000 * max(seconds):.2f}; "
                f"block length median {np.median(block_lengths):.0f}"
            )


if __name__ == "__main__":
    main()
