"""
GIGs to save, for evaluating storage formats: realistic ones from giglib's simulators, and
larger synthetic tables with plausible values. All are deterministic (fixed seeds).
"""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))  # giglib from this checkout

import giglib


def _lists_not_tuples(value):
    """Tuples in metadata come back from JSON as lists: convert them first (see README)"""
    if isinstance(value, tuple | list):
        return [_lists_not_tuples(v) for v in value]
    if isinstance(value, dict):
        return {k: _lists_not_tuples(v) for k, v in value.items()}
    return value


def single_origin(tuples_as_lists=True):
    """Duplications, deletions and unequal crossovers; node metadata records the events"""
    from giglib.tools.simulation.single_origin import sim_single_origin

    gig = sim_single_origin(
        500,
        300,
        duplication_rate=0.01,
        deletion_rate=0.01,
        recombination_rate=0.05,
        min_chain_length=5,
        max_gap=2,
        min_chain_fraction=0.5,
        simplify_interval=20,
        random_seed=1,
    )
    tables = gig.tables.copy()
    tables.metadata = {"simulator": {"name": "sim_single_origin", "population_size": 500, "seed": 1}}
    if tuples_as_lists:
        for u in range(len(tables.nodes)):
            row = tables.nodes[u]
            tables.nodes[u] = row._replace(metadata=_lists_not_tuples(row.metadata))
    return tables


def two_chromosomes():
    """A diploid forward simulation with recombination, on two chromosomes, with individuals"""
    from giglib.tools.simulation.one_break_inversions import DTWF_one_break_no_rec_inversions_slow_sim

    sim = DTWF_one_break_no_rec_inversions_slow_sim()
    gig = sim.run(20, [10_000, 5_000], 30, num_chromosomes=2, random_seed=1)
    return gig.tables.copy()


def rearrangements():
    """
    Inversions (which overlap), duplications, deletions and unequal crossovers, with a
    mutation (without sites) in every genome: the random tables of giglib's tests
    """
    sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "tests"))
    import gigutil

    return gigutil.random_tables(1, generations=100, size=30, recombination=0.2)


def indels(samples=2000, length=2_000_000):
    """
    msprime genealogies with SNPs and indels (mutations with multi-character derived
    states, and iedges that shift coordinates), with individuals and node metadata
    """
    import msprime

    from giglib.tools import indels as gindels
    from giglib.tools.simulation.indels_backward import add_indels

    ts = msprime.sim_ancestry(
        samples, sequence_length=length, recombination_rate=1e-8, population_size=10_000, random_seed=1
    )
    ts = msprime.sim_mutations(ts, rate=1e-8, random_seed=1)
    ts = add_indels(ts, 2e-9, random_seed=2)
    tables = gindels.from_tree_sequence(ts).tables.copy()
    return tables


def synthetic(num_iedges, *, metadata="none", seed=1):
    """
    Synthetic tables with ``num_iedges`` iedges, half as many nodes, and a tenth as many
    mutations, with values like those of a simulation (sorted by child, short intervals,
    mostly unchanged coordinates, a few inversions, two chromosomes). Not valid as a GIG:
    for timing storage only. ``metadata`` is "none", "small" (a dict of ~30 bytes as
    JSON) or "large" (~1 kB).
    """
    rng = np.random.default_rng(seed)
    num_nodes = max(2, num_iedges // 2)
    num_mutations = num_iedges // 10
    tables = giglib.Tables(time_units="generations", initial_sizes={"nodes": num_nodes, "iedges": num_iedges})
    nodes = np.empty(num_nodes, dtype=tables.nodes._datastore.dtype)
    nodes["time"] = np.sort(rng.exponential(1000, num_nodes))
    nodes["flags"] = np.where(np.arange(num_nodes) < num_nodes // 10, 1, 0)
    nodes["individual"] = -1
    if metadata == "none":
        extra = [[None] for _ in range(num_nodes)]
    elif metadata == "small":
        extra = [[{"events": {"crossover": [int(x), int(x) + 3]}}] for x in rng.integers(0, 10**6, num_nodes)]
    elif metadata == "large":
        extra = [[{"origin": "x" * 1000, "id": int(i)}] for i in range(num_nodes)]
    else:
        raise ValueError(metadata)
    tables.nodes._append_rows(nodes, extra)

    iedges = np.empty(num_iedges, dtype=tables.iedges._datastore.dtype)
    child = np.sort(rng.integers(0, num_nodes // 2, num_iedges))
    left = rng.integers(0, 10**7, num_iedges)
    span = rng.geometric(1e-4, num_iedges)
    shift = np.where(rng.random(num_iedges) < 0.05, rng.integers(-100, 100, num_iedges), 0)
    inverted = rng.random(num_iedges) < 0.01
    iedges["child"] = child
    iedges["parent"] = child + rng.integers(1, num_nodes // 2, num_iedges)
    iedges["child_left"] = left
    iedges["child_right"] = left + span
    iedges["parent_left"] = np.where(inverted, left + span + shift, left + shift)
    iedges["parent_right"] = np.where(inverted, left + shift, left + span + shift)
    iedges["child_chromosome"] = iedges["parent_chromosome"] = rng.integers(0, 2, num_iedges)
    iedges["edge"] = -1
    tables.iedges._append_rows(iedges)

    mutations = np.empty(num_mutations, dtype=tables.mutations._datastore.dtype)
    mutations["node"] = rng.integers(0, num_nodes, num_mutations)
    mutations["position"] = rng.integers(0, 10**7, num_mutations)
    mutations["chromosome"] = rng.integers(0, 2, num_mutations)
    mutations["time"] = np.nan
    states = np.array(list("ACGT"))[rng.integers(0, 4, num_mutations)].tolist()
    tables.mutations._append_rows(mutations, [[s, None] for s in states])
    return tables


REALISTIC = {
    "single_origin": single_origin,
    "rearrangements": rearrangements,
    "two_chromosomes": two_chromosomes,
    "indels": indels,
}
