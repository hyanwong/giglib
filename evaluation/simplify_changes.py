"""
How much of a fully simplified graph changes when it is simplified again, some generations
later (the first open question of incremental simplification, in the simplification design note).

A forward simulation from msprime founders (50 Mb, 20 kb chains, as case population_size) is
simplified fully every INTERVAL generations. After each simplification, the result T1 is compared
with the previous one, T0, by original node IDs: an iedge of T0 that is in T1 unchanged (same
child, parent, coordinates and chromosomes) is work that an incremental simplification could
skip. The rest of T0's iedges (removed or changed), and T1's new ones, are the least work it must
do. Also: how far above the previous samples (S0) the changed iedges of T0 are, in generations.

Each round is timed too, to give the share of a run spent simplifying. The comparison keeps
every iedge of T0 and T1 as Python tuples, so it needs much more memory than the simulation
(a peak footprint of about 80 GB at 10,000 diploids).

Usage: python evaluation/simplify_changes.py NUM_DIPLOIDS [INTERVAL [ROUNDS]]
e.g. python evaluation/simplify_changes.py 100 10 19
"""

import collections
import sys
import time

import common  # noqa: F401 (puts this checkout's giglib first on the path)
import numpy as np

from giglib.tools.simulation.indels_backward import add_indels
from giglib.tools.simulation.microsatellites_backward import microsatellites_tree_sequence
from giglib.tools.simulation.microsatellites_forward import DTWF_microsatellite_sim

n = int(sys.argv[1])
interval = int(sys.argv[2]) if len(sys.argv) > 2 else 10
rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 4
length = 50_000_000
ms = {x: 1 + i % 4 for i, x in enumerate(range(1000, length, 2000))}
ts = microsatellites_tree_sequence(
    n,
    length,
    [(x, "N" * u) for x, u in ms.items()],
    max_units=20,
    population_size=1e4,
    recombination_rate=1e-8,
    mutation_rate=1e-4,
    random_seed=1,
)
ts = add_indels(ts, 1e-9, microsatellites=ms, random_seed=1)
params = {"mutation_rate": 1e-4, "min_chain_length": 20_000, "max_gap": 100, "sample_crossovers": True}
conv = DTWF_microsatellite_sim([], **params)
founders = conv.run_from_tree_sequence(ts, ms, 0, random_seed=1)
sim = DTWF_microsatellite_sim([], **params)
sim.run_from_graph(founders, loci=conv.loci, gens=0, random_seed=1)
print(f"{n} diploids, 50 Mb, full simplification every {interval} generations; founders: {len(founders.iedges)} iedges")


def current():
    return [u for nodes in sim.pop.values() for u in nodes]


def full_simplify():
    """Simplify the simulation fully; return the node map (old ID -> new ID)"""
    old = current()
    sim.tables.sort()
    sim.validate()
    node_map = sim.tables.simplify(old)
    sim.pop = {i: tuple(int(node_map[u]) for u in nodes) for i, nodes in sim.pop.items()}
    sim._remap_nodes(node_map, old)
    return node_map


def iedge_set(tables, ids):
    """The iedges, with nodes given by ``ids`` (e.g. original IDs)"""
    d = tables.iedges._data
    rows = zip(
        ids[d["child"]].tolist(),
        ids[d["parent"]].tolist(),
        d["child_left"].tolist(),
        d["child_right"].tolist(),
        d["parent_left"].tolist(),
        d["parent_right"].tolist(),
        d["child_chromosome"].tolist(),
        d["parent_chromosome"].tolist(),
    )
    return collections.Counter(rows)


generation = 0
for _ in range(interval):
    generation += 1
    sim.new_population(-generation, size=n)
full_simplify()  # T0: minimal for the population at this generation
for _ in range(rounds):
    t0 = sim.tables.copy()
    s0_time = -generation
    # T0's node IDs are kept as rows are added, so they are the "original" IDs here
    start = time.perf_counter()
    for _ in range(interval):
        generation += 1
        sim.new_population(-generation, size=n)
    generations_time = time.perf_counter() - start
    num_rows = len(sim.tables.iedges)
    start = time.perf_counter()
    node_map = full_simplify()
    elapsed = time.perf_counter() - start
    t1 = sim.tables
    # T1's nodes by their IDs in T0 (new nodes, below S0, get IDs >= len(t0.nodes))
    original = np.full(len(t1.nodes), -1, dtype=np.int64)
    kept = np.flatnonzero(node_map >= 0)
    original[node_map[kept]] = kept
    before = iedge_set(t0, np.arange(len(t0.nodes)))
    after = iedge_set(t1, original)
    unchanged = sum((before & after).values())
    changed_t0 = before - after
    new_t1 = after - before
    # How far above S0 are T0's changed iedges (by their child's time)
    heights = collections.Counter()
    for (child, *_), count in changed_t0.items():
        h = t0.nodes.time[child] - s0_time
        heights["0 (S0)" if h == 0 else "1-10" if h <= 10 else "11-100" if h <= 100 else ">100"] += count
    gone = set(np.flatnonzero(node_map[: len(t0.nodes)] < 0).tolist())
    why = collections.Counter()
    for (child, parent, *_), count in changed_t0.items():
        why["child removed" if child in gone else "parent removed" if parent in gone else "both kept"] += count
    removed_nodes = len(t0.nodes) - int(np.sum(node_map[: len(t0.nodes)] >= 0))
    print(
        f"generations {-s0_time}->{generation}: {generations_time:.1f} s for the generations, "
        f"full simplify {elapsed:.1f} s ({100 * elapsed / (generations_time + elapsed):.0f}% of the round; "
        f"{num_rows} -> {len(t1.iedges)} iedges); "
        f"of T0's {len(t0.iedges)} iedges, {unchanged} unchanged ({100 * unchanged / len(t0.iedges):.1f}%), "
        f"{sum(changed_t0.values())} removed or changed; {sum(new_t1.values())} new in T1 "
        f"(of which {sum(c for k, c in new_t1.items() if k[0] >= len(t0.nodes))} with a new child); "
        f"{removed_nodes} of T0's {len(t0.nodes)} nodes removed",
        flush=True,
    )
    print(
        f"    changed iedges of T0, by generations of their child above S0: {dict(sorted(heights.items()))}",
        flush=True,
    )
    print(f"    changed iedges of T0, by what happened: {dict(why)}", flush=True)
