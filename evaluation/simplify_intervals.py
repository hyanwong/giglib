"""
The time of a forward simulation from founders with an msprime-generated history, with
different schedules of restricted simplification (with a horizon at the founders) and full
simplification, e.g. to choose ``simplify_interval`` and ``full_simplify_interval`` for the
simulators. Each schedule is given as "RESTRICTED,FULL": RESTRICTED is the interval between
restricted simplifications, in generations, and FULL is the interval between full ones, or
"@G" for a single full simplification at generation G; "none" for none. Every run is
simplified fully at the end ("none,none" simplifies only then). The time of each run is split into simulating
(the meioses), the restricted and full simplifications during the run, and the final one.

The settings are those of case ``population_size`` of performance.py: a microsatellite every
2 kb, small indels, and chains of homology of at least 20 kb (``--chain``). The forward
generations are at negative times, so the founders stay at time 0, which is the horizon.
With ``--rounds``, the schedules are run again, in reverse order every other round, and the
results are written to results/ (``--output``).

Usage: python evaluation/simplify_intervals.py NUM_DIPLOIDS LENGTH GENERATIONS SCHEDULE [SCHEDULE ...]
       [--rounds N] [--chain LENGTH] [--output FILE]
e.g. python evaluation/simplify_intervals.py 300 50000000 100 10,none 10,10 10,@10 --rounds 2
"""

import argparse
import csv
import time

import common

from giglib.tools.simulation.indels_backward import add_indels
from giglib.tools.simulation.microsatellites_backward import microsatellites_tree_sequence
from giglib.tools.simulation.microsatellites_forward import DTWF_microsatellite_sim


def parse_schedule(text):
    """(restricted interval, full interval, generation of a single full simplification)"""
    restricted, full = text.split(",")
    restricted = None if restricted == "none" else int(restricted)
    once = None
    if full.startswith("@"):
        full, once = None, int(full[1:])
    else:
        full = None if full == "none" else int(full)
    return restricted, full, once


def run(founders, loci, params, num_diploids, generations, schedule):
    restricted, full, once = schedule
    sim = DTWF_microsatellite_sim([], **params)
    sim.run_from_graph(founders, loci, 0, random_seed=1)
    times = {"simulation": 0, "restricted": 0, "full": 0}
    for generation in range(1, generations + 1):
        start = time.perf_counter()
        sim.new_population(-generation, size=num_diploids)
        times["simulation"] += time.perf_counter() - start
        if generation == generations:
            break  # simplified fully below
        if generation == once or (full is not None and generation % full == 0):
            kind, horizon = "full", None
        elif restricted is not None and generation % restricted == 0:
            kind, horizon = "restricted", 0
        else:
            continue
        start = time.perf_counter()
        sim.simplify(horizon=horizon)
        times[kind] += time.perf_counter() - start
    iedges_before_final = len(sim.tables.iedges)
    start = time.perf_counter()
    sim.simplify()
    times["final"] = time.perf_counter() - start
    times["total"] = sum(times.values())
    return times, iedges_before_final, len(sim.tables.iedges)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("num_diploids", type=int)
    parser.add_argument("length", type=int)
    parser.add_argument("generations", type=int)
    parser.add_argument("schedules", nargs="+")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--chain", type=int, default=20_000, help="min_chain_length (default 20 kb)")
    parser.add_argument("--output", help="CSV file in results/ (default: simplify_intervals_<diploids>.csv)")
    args = parser.parse_args()
    schedules = {text: parse_schedule(text) for text in args.schedules}

    microsatellites = {x: 1 + i % 4 for i, x in enumerate(range(1000, args.length, 2000))}
    ts = microsatellites_tree_sequence(
        args.num_diploids,
        args.length,
        [(x, "N" * u) for x, u in microsatellites.items()],
        max_units=20,
        population_size=1e4,
        recombination_rate=1e-8,
        mutation_rate=1e-4,
        random_seed=1,
    )
    ts = add_indels(ts, 1e-9, microsatellites=microsatellites, random_seed=1)
    params = {"mutation_rate": 1e-4, "min_chain_length": args.chain, "max_gap": 100, "sample_crossovers": True}
    converter = DTWF_microsatellite_sim([], **params)
    founders = converter.run_from_tree_sequence(ts, microsatellites, 0, random_seed=1)
    loci = dict(converter.loci)
    print(
        f"{args.num_diploids} diploids, {args.length / 1e6:g} Mb, {args.generations} generations, "
        f"chains of {args.chain} (founders: {len(founders.iedges)} iedges)",
        flush=True,
    )

    rows = []
    provenance = common.provenance()
    for r in range(args.rounds):
        for text in args.schedules if r % 2 == 0 else args.schedules[::-1]:
            times, before, after = run(founders, loci, params, args.num_diploids, args.generations, schedules[text])
            print(
                f"round {r + 1}, schedule {text:>8}: total {times['total']:7.1f} s (simulating "
                f"{times['simulation']:7.1f}, restricted {times['restricted']:6.1f}, full {times['full']:6.1f}, "
                f"final {times['final']:5.1f}); {before} iedges before the final simplification, {after} after",
                flush=True,
            )
            rows.append(
                {
                    "num_diploids": args.num_diploids,
                    "length": args.length,
                    "generations": args.generations,
                    "chain": args.chain,
                    "schedule": text,
                    "round": r + 1,
                    **times,
                    "iedges_before_final": before,
                    "iedges_after": after,
                    **provenance,
                }
            )
    common.RESULTS.mkdir(exist_ok=True)
    output = common.RESULTS / (args.output or f"simplify_intervals_{args.num_diploids}.csv")
    with open(output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Written to {output}")


if __name__ == "__main__":
    main()
