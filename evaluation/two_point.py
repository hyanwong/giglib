"""
Phase 0 of searching for homology from a guess (see the "Finding homology quickly" design
note): find the homologue in genome v of a position x of genome u by tracing x and a guess
y up through the graph, and correcting the guess by the difference between their positions
in the most recent node that both lineages pass through.

This is a prototype, to measure whether the idea works, not part of giglib. It uses
genomes simulated backward with msprime, with microsatellites (as in the ``genome_length``
case of performance.py), converted to a GIG: the alignment coordinates of the tree sequence
give the true allelic homologue of every position, so each answer can be checked exactly.

Usage: python evaluation/two_point.py [--sizes 1000 5000] [--queries 200] [--output ...]
(sizes in kb)
"""

import argparse
import bisect
import collections
import time

import common  # noqa: F401 (puts this checkout's giglib first on the path)
import numpy as np

from giglib import PositionMap
from giglib.tools import indels

# A step of a lineage: the node, chromosome and position reached, the iedge it was reached
# through (None at the start), the map from the start's coordinates to the node's, and the
# span: the interval of the start genome (around the traced position) that reaches the node
# through the same iedges, so with the same map
Step = collections.namedtuple("Step", "node, chromosome, position, iedge, to_node, span")
IDENTITY = PositionMap(1, 0)


class Tracer:
    """
    Traces single positions up through the iedges of some tables, which must be sorted (so
    that each node's iedges are in order of ``child_left``, for each chromosome)
    """

    def __init__(self, tables):
        self.tables = tables
        self.iedges = tables.iedges
        self.child_left = tables.iedges.child_left
        self.child_right = tables.iedges.child_right
        self._ids = {}  # (node, chromosome): (iedge IDs, their child_left), built when first needed

    def _iedges_above(self, node, chromosome):
        key = (node, chromosome)
        if key not in self._ids:
            ids = self.iedges.ids_for_child(node, chromosome=chromosome)
            self._ids[key] = (ids, self.child_left[ids].tolist())
        return self._ids[key]

    def lineage(self, u, x, chromosome=0):
        """
        The lineage of position ``x`` of ``u``: a list of steps, from ``u`` up to the node
        where it has no parent, each giving the node, chromosome and position, and the ID of
        the iedge through which it was reached (None for ``u``)
        """
        path = [Step(u, chromosome, x, None, IDENTITY, (0, np.inf))]
        node, position, to_node, span = u, x, IDENTITY, (0, np.inf)
        while True:
            ids, lefts = self._iedges_above(node, chromosome)
            i = bisect.bisect_right(lefts, position) - 1
            if i < 0 or self.child_right[ids[i]] <= position:
                return path  # no parent here
            ie = self.iedges[int(ids[i])]
            # The part of the start genome that goes through this iedge too
            ends = to_node.inverse().interval(ie.child_left, ie.child_right)
            span = (max(span[0], min(ends)), min(span[1], max(ends)))
            to_parent = PositionMap.from_iedge(ie)
            position = to_parent.position(position)
            to_node = to_node.then(to_parent)
            node, chromosome = ie.parent, ie.parent_chromosome
            path.append(Step(node, chromosome, position, int(ids[i]), to_node, span))


def map_down(tracer, path, level, position):
    """
    Map ``position`` of the node at ``level`` of ``path`` down the path, through the inverse
    of each iedge on it, to the genome at the bottom. Returns the position, and whether it
    stayed within every iedge (in which case it is homologous to ``position`` through that
    node); if not, the position is extrapolated (each map applied regardless), as a guess.
    """
    within = True
    for step in reversed(path[1 : level + 1]):
        ie = tracer.iedges[step.iedge]
        if not min(ie.parent_left, ie.parent_right) <= position < max(ie.parent_left, ie.parent_right):
            within = False
        position = PositionMap.from_iedge(ie).inverse().position(position)
    return position, within


def block(x_step, y_step):
    """
    The block of homology through a node that two lineages share (at ``x_step`` and
    ``y_step``): the intervals of u and of v, within the spans of the two lineages, that
    reach the same positions of the node, as (u_left, u_right, v_ends), or None if they
    don't overlap
    """
    x_ends = x_step.to_node.interval(*x_step.span)
    y_ends = y_step.to_node.interval(*y_step.span)
    left, right = max(min(x_ends), min(y_ends)), min(max(x_ends), max(y_ends))
    if left >= right:
        return None
    u_ends = x_step.to_node.inverse().interval(left, right)
    return (min(u_ends), max(u_ends), y_step.to_node.inverse().interval(left, right))


def search(tracer, u, x, v, guess, length_v, *, max_steps=20):
    """
    Search for a homologue in ``v`` of position ``x`` of ``u``, starting from ``guess``.
    Returns (the homologue or None, the block of homology containing it or None, the
    number of steps, the nodes on x's lineage, the total nodes on the lineages of the
    guesses)
    """
    x_path = tracer.lineage(u, x)
    x_at = {(s.node, s.chromosome): s for s in x_path}
    y, seen, traced = guess, set(), 0
    # If a guess's lineage never meets x's, it is in a local tree whose ancestry doesn't
    # reach x's: try just beyond the ends of its span (where the local tree changes),
    # moving outwards on both sides in turn
    outwards = collections.deque()
    for steps in range(1, max_steps + 1):
        seen.add(y)
        y_path = tracer.lineage(v, y)
        traced += len(y_path)
        level = next((k for k, s in enumerate(y_path) if (s.node, s.chromosome) in x_at), None)
        if level is None:
            left, right = y_path[-1].span
            for z in (left - 1, right):
                if 0 <= z < length_v and z not in seen:
                    outwards.append(z)
            if not outwards:
                return None, None, steps, len(x_path), traced  # nowhere left to look
            y = outwards.popleft()
            continue
        shared = y_path[level]
        x_step = x_at[(shared.node, shared.chromosome)]
        a_x = x_step.position
        if a_x == shared.position:
            return y, block(x_step, shared), steps, len(x_path), traced
        y_new, within = map_down(tracer, y_path, level, a_x)
        if within:
            # The block is found from the lineage of the homologue, as y's may not reach
            # the node at a_x within its span
            y_path = tracer.lineage(v, y_new)
            traced += len(y_path)
            y_step = next(s for s in y_path if (s.node, s.chromosome) == (shared.node, shared.chromosome))
            return y_new, block(x_step, y_step), steps, len(x_path), traced
        y = min(max(y_new, 0), length_v - 1)
        if y in seen:
            return None, None, steps, len(x_path), traced  # going round in circles
    return None, None, max_steps, len(x_path), traced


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
        tracer = Tracer(gig.tables)
        print(f"size {size} kb: simulated and converted in {time.perf_counter() - start:.1f} s")
        samples = sorted(gaps)
        for guess_name in ["proportional", "true+100", "true+10000", "true+1000000"]:
            results = collections.Counter()
            steps, x_nodes, traced, seconds, block_lengths = [], [], [], [], []
            for _ in range(args.pairs):
                u, v = (int(s) for s in rng.choice(samples, 2, replace=False))
                length_u, length_v = gig.sequence_length(u), gig.sequence_length(v)
                for x in rng.integers(0, length_u, args.queries):
                    x = int(x)
                    truth = true_homologue(gaps, u, x, v)
                    if guess_name == "proportional":
                        guess = x * length_v // length_u
                    else:
                        reference = truth if truth is not None else x * length_v // length_u
                        guess = reference + int(guess_name.split("+")[1]) * int(rng.choice([-1, 1]))
                    guess = min(max(guess, 0), length_v - 1)
                    t = time.perf_counter()
                    found, found_block, n, nx, ny = search(tracer, u, x, v, guess, length_v)
                    seconds.append(time.perf_counter() - t)
                    if found_block is not None:
                        assert found_block[0] <= x < found_block[1]
                        block_lengths.append(found_block[1] - found_block[0])
                        # Check positions across the block against the truth
                        to_v = PositionMap.from_intervals(found_block[:2], found_block[2])
                        for z in np.linspace(found_block[0], found_block[1] - 1, 5).astype(int).tolist():
                            if true_homologue(gaps, u, z, v) != to_v.position(z):
                                results["block wrong somewhere"] += 1
                                break
                    steps.append(n)
                    x_nodes.append(nx)
                    traced.append(ny)
                    if truth is None:
                        results["no truth (gap in v)" + (", none found" if found is None else ", found one")] += 1
                    elif found == truth:
                        results["correct"] += 1
                    elif found is None:
                        results["not found"] += 1
                    else:
                        results["wrong"] += 1
            print(
                f"  guess {guess_name}: {dict(results)}; steps mean {np.mean(steps):.2f}, max {max(steps)}; "
                f"nodes on x's lineage mean {np.mean(x_nodes):.1f}; nodes traced for guesses mean "
                f"{np.mean(traced):.1f}; ms per query mean {1000 * np.mean(seconds):.3f}, "
                f"max {1000 * max(seconds):.2f}; block length median "
                f"{np.median(block_lengths) if block_lengths else float('nan'):.0f}, "
                f"mean {np.mean(block_lengths) if block_lengths else float('nan'):.0f}"
            )


if __name__ == "__main__":
    main()
