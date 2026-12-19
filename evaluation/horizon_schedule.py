"""
How often to simplify fully, in a forward simulation started from msprime founders: the
cost of simplifying with a horizon at the founders (every 10 generations) as the simulation
goes on, and, every 50 generations (or FULL_EVERY), the cost of a full simplification (on a copy) and how
much of the founders' history it would remove (see the "Starting from a realistic
population, and simplifying" section of the simulations docs). The founders are at time 0
and the forward generations at negative times, so the horizon stays at 0.

Usage: python evaluation/horizon_schedule.py NUM_DIPLOIDS GENERATIONS [LENGTH [FULL_EVERY]]
(FULL_EVERY must be a positive multiple of 10)
"""

import sys
import time

import common  # noqa: F401 (puts this checkout's giglib first on the path)
import numpy as np

from giglib.tools.simulation.indels_backward import add_indels
from giglib.tools.simulation.microsatellites_backward import microsatellites_tree_sequence
from giglib.tools.simulation.microsatellites_forward import DTWF_microsatellite_sim

num_diploids, generations = int(sys.argv[1]), int(sys.argv[2])
length = int(sys.argv[3]) if len(sys.argv) > 3 else 10_000_000
interval = 10
full_every = int(sys.argv[4]) if len(sys.argv) > 4 else 50
if full_every <= 0 or full_every % interval != 0:
    raise ValueError(
        f"FULL_EVERY must be a positive multiple of {interval}, the interval between restricted simplifications"
    )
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
params = {"mutation_rate": 1e-4, "min_chain_length": 1000, "max_gap": 100, "sample_crossovers": True}
converter = DTWF_microsatellite_sim([], **params)
founders = converter.run_from_tree_sequence(ts, microsatellites, 0, random_seed=1)
sim = DTWF_microsatellite_sim([], **params)
sim.run_from_graph(founders, loci=converter.loci, gens=0, random_seed=1)
history_iedges = int(np.sum(sim.tables.nodes.time[sim.tables.iedges.child] >= 0))
print(f"{num_diploids} diploids, {length / 1e6:g} Mb: founders' history {history_iedges} iedges")
print("gen  sim_s  restricted_s  iedges  history_iedges | full_s  full_iedges  history_removed")


sim_time = 0
for g in range(1, generations + 1):
    start = time.perf_counter()
    sim.new_population(-g, size=num_diploids)
    sim_time += time.perf_counter() - start
    if g % interval:
        continue
    samples = [u for nodes in sim.pop.values() for u in nodes]
    line = f"{g:4d}  {sim_time:5.2f}"
    sim_time = 0
    sim.tables.sort()
    sim.tables.validate()
    if g % full_every == 0:
        # What a full simplification would cost, and leave (on a copy)
        tables = sim.tables.copy()
        start = time.perf_counter()
        tables.simplify(samples)
        full_time = time.perf_counter() - start
        full_iedges = len(tables.iedges)
        full_history = int(np.sum(tables.nodes.time[tables.iedges.child] >= 0))
    start = time.perf_counter()
    sim.simplify(horizon=0)
    horizon_time = time.perf_counter() - start
    history = int(np.sum(sim.tables.nodes.time[sim.tables.iedges.child] >= 0))
    line += f"  {horizon_time:12.2f}  {len(sim.tables.iedges):6d}  {history:14d}"
    if g % full_every == 0:
        line += f" | {full_time:6.2f}  {full_iedges:11d}  {100 * (1 - full_history / history):5.1f}%"
    print(line, flush=True)
