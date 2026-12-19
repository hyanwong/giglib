"""
The total time of a forward simulation from msprime founders, with different schedules of
restricted simplification (with a horizon at the founders) and full simplification, given as
"RESTRICTED,FULL" intervals in generations ("-" for none; "-,-" simplifies only once, at the
end), e.g. to choose ``simplify_interval`` and ``full_simplify_interval`` for the simulators.

Usage: python evaluation/simplify_intervals.py NUM_DIPLOIDS LENGTH GENERATIONS SCHEDULE [SCHEDULE ...]
e.g. python evaluation/simplify_intervals.py 50 10000000 100 -,- 10,- 20,- 50,- -,10
"""

import sys
import time

import common  # noqa: F401 (puts this checkout's giglib first on the path)

from giglib.tools.simulation.indels_backward import add_indels
from giglib.tools.simulation.microsatellites_backward import microsatellites_tree_sequence
from giglib.tools.simulation.microsatellites_forward import DTWF_microsatellite_sim

num_diploids, length, gens = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
microsatellites = {x: 1 + i % 4 for i, x in enumerate(range(1000, length, 2000))}
ts = microsatellites_tree_sequence(
    num_diploids,
    length,
    [(x, "N" * u) for x, u in microsatellites.items()],
    max_units=20,
    population_size=1e4,
    recombination_rate=1e-8,
    mutation_rate=1e-4,
    random_seed=1,
)
ts = add_indels(ts, 1e-9, microsatellites=microsatellites, random_seed=1)
params = {"mutation_rate": 1e-4, "min_chain_length": 1000, "max_gap": 100, "sample_crossovers": True}
converter = DTWF_microsatellite_sim([], **params)
founders = converter.run_from_tree_sequence(ts, microsatellites, 0, random_seed=1)
loci = converter.loci
print(f"{num_diploids} diploids, {length / 1e6:g} Mb, {gens} generations")


def parse_interval(text):
    return None if text == "-" else int(text)


schedules = [tuple(parse_interval(part) for part in arg.split(",")) for arg in sys.argv[4:]]
for interval, full in schedules:
    sim = DTWF_microsatellite_sim([], simplify_interval=interval, full_simplify_interval=full, **params)
    start = time.perf_counter()
    gig = sim.run_from_graph(founders, loci=loci, gens=gens, random_seed=1)
    elapsed = time.perf_counter() - start
    if interval is None and full is None:  # (no simplification during the run: simplify once at the end)
        start2 = time.perf_counter()
        gig = gig.simplify(gig.sample_nodes(time=0).ids)
        elapsed += time.perf_counter() - start2
    print(f"restricted every {interval}, full every {full}: {elapsed:6.1f} s, {len(gig.iedges)} iedges", flush=True)
