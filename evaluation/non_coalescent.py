"""
The effect of keeping the non-coalescent regions of kept nodes when simplifying
(``simplify(non_coalescent=...)``: "remove", "adjacent" or "keep"; see the simplification
design note), on the result of a forward simulation from founders with an msprime-generated
history: the time to simplify, the iedges and nodes kept, and the time and stabs to place a
crossover between the two genomes of each individual in the simplified graph
(``recombination.sample_crossover``), with chains of 1 kb and 20 kb.

Usage: python evaluation/non_coalescent.py [NUM_DIPLOIDS [LENGTH [GENERATIONS]]]
"""

import sys
import time

import common  # noqa: F401 (puts this checkout's giglib first on the path)
import numpy as np

from giglib.tools import recombination
from giglib.tools.simulation.indels_backward import add_indels
from giglib.tools.simulation.microsatellites_backward import microsatellites_tree_sequence
from giglib.tools.simulation.microsatellites_forward import DTWF_microsatellite_sim

num_diploids = int(sys.argv[1]) if len(sys.argv) > 1 else 20
length = int(sys.argv[2]) if len(sys.argv) > 2 else 10_000_000
generations = int(sys.argv[3]) if len(sys.argv) > 3 else 50

microsatellites = {x: 1 + i % 4 for i, x in enumerate(range(1000, length, 2000))}
ts = microsatellites_tree_sequence(
    num_diploids,
    length,
    [(x, "N" * unit) for x, unit in microsatellites.items()],
    max_units=20,
    population_size=1e4,
    recombination_rate=1e-8,
    mutation_rate=1e-4,
    random_seed=1,
)
ts = add_indels(ts, 1e-9, microsatellites=microsatellites, random_seed=1)
sim = DTWF_microsatellite_sim([], mutation_rate=1e-4, min_chain_length=1000, max_gap=100, sample_crossovers=True)
gig = sim.run_from_tree_sequence(ts, microsatellites, generations, random_seed=1)
# The last generation, in the order of the simulation's population, so that after
# simplifying, the genomes of individual i are nodes 2i and 2i + 1
order = [u for nodes in sim.pop.values() for u in nodes]
excluded = [sim._loci_intervals(u) for u in order]
print(
    f"{num_diploids} diploids, {length / 1e6:g} Mb, {generations} generations: "
    f"{len(gig.nodes)} nodes, {len(gig.iedges)} iedges before simplifying"
)

stabs = 0
block_at = recombination._block_at


def counted_block_at(*args):
    global stabs
    stabs += 1
    return block_at(*args)


recombination._block_at = counted_block_at

for non_coalescent in ("remove", "adjacent", "keep"):
    tables = gig.dump_tables()
    start = time.perf_counter()
    tables.simplify(order, non_coalescent=non_coalescent)
    simplify_time = time.perf_counter() - start
    line = f"{non_coalescent:>8}: simplify {simplify_time:5.2f} s, "
    line += f"{len(tables.nodes):6d} nodes, {len(tables.iedges):7d} iedges"
    for min_chain_length in (1000, 20_000):
        rng = np.random.default_rng(1)
        stabs = 0
        n = 0
        start = time.perf_counter()
        for _ in range(5):
            for i in range(num_diploids):
                u, v = 2 * i, 2 * i + 1
                recombination.sample_crossover(
                    tables,
                    u,
                    v,
                    rng,
                    u_length=tables.iedges.max_pos_as_child(u, chromosome=0),
                    v_length=tables.iedges.max_pos_as_child(v, chromosome=0),
                    min_chain_length=min_chain_length,
                    max_gap=100,
                    u_excluded=excluded[u],
                    v_excluded=excluded[v],
                )
                n += 1
        per = (time.perf_counter() - start) / n
        line += f" | {min_chain_length // 1000:2d} kb: {per * 1000:5.2f} ms, {stabs / n:5.1f} stabs"
    print(line, flush=True)
