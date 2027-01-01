"""
How the simulator of transposable elements with marks (``DTWF_TE_mark_sim``, the faster one:
once dead, always dead) scales with the number of copies on a chromosome, and with the
population size. Crossovers are placed by sampling, and the simulator simplifies as it goes.
Excision is set equal to transposition, so that the number of competent copies stays about
where it starts, while a low mutation rate lets dead copies accumulate. Each case runs
``--burn-in`` generations, then ``--gens`` timed generations, and a row gives the time per
generation, and per birth (one genome) the time placing the crossover, the time on the rest
of the plan (the TEs: transposition, excision, mutation and marks), and the rest of the time
per birth (adding rows, validating and simplifying), with the mean competent copies per
genome at the end. Cases run one at a time.

Usage: python evaluation/te_scaling.py [--copies 10 30 100 300 1000] [--diploids 50 100 200 400 800] [--quick]
"""

import argparse
import time

import common  # noqa: F401 (puts this checkout's giglib first on the path)
import numpy as np
from te_simulators import founder_starts, timed

from giglib.tools.simulation.transposable_elements_forward import DTWF_TE_mark_sim


def with_active(cls, num_active):
    """
    A subclass in which only ``num_active`` of the founders' copies (evenly spaced) are
    competent, and the rest are treated as dead from the start (for timing only: their
    deaths aren't recorded as marks, so the GIG doesn't give the same competent copies)
    """

    class WithActive(cls):
        def _founder_cache(self):
            copies = super()._founder_cache()
            if num_active == 0:
                return []
            step = max(len(copies) // num_active, 1)
            return copies[::step][:num_active]

    WithActive.__name__ = cls.__name__
    return WithActive


def run_case(num_copies, diploids, args):
    rate = args.transposition_rate
    cls = DTWF_TE_mark_sim if args.active is None else with_active(DTWF_TE_mark_sim, args.active)
    sim = timed(cls)(
        args.element_length,
        founder_starts(args.genome_length, args.element_length, num_copies),
        transposition_rate=rate,
        excision_rate=rate,
        mutation_rate=args.mutation_rate,
        min_chain_length=args.min_chain_length,
        max_gap=args.max_gap,
        simplify_interval=args.simplify_interval,
        full_simplify_interval=args.full_simplify_interval,
    )
    sim.run(num_diploids=diploids, seq_lens=[args.genome_length], gens=args.burn_in, random_seed=args.seed)
    sim.plan_time, sim.crossover_time, sim.births = 0.0, 0.0, 0
    start = time.perf_counter()
    sim.run_more(diploids, args.gens)
    total = time.perf_counter() - start
    births = sim.births
    competent = np.mean([len(c) for c in sim.copies.values()])
    print(
        f"{num_copies},{diploids},{total / args.gens:.3f},"
        f"{1e3 * sim.crossover_time / births:.3f},"
        f"{1e3 * (sim.plan_time - sim.crossover_time) / births:.3f},"
        f"{1e3 * (total - sim.plan_time) / births:.3f},"
        f"{competent:.1f}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--copies", type=int, nargs="+", default=[10, 30, 100, 300, 1000])
    parser.add_argument("--diploids", type=int, nargs="+", default=[50, 100, 200, 400, 800])
    parser.add_argument("--fixed-copies", type=int, default=100, help="copies when varying the population")
    parser.add_argument("--fixed-diploids", type=int, default=100, help="diploids when varying the copies")
    parser.add_argument("--genome-length", type=int, default=1_000_000)
    parser.add_argument("--element-length", type=int, default=300)
    parser.add_argument("--transposition-rate", type=float, default=0.01)
    parser.add_argument("--mutation-rate", type=float, default=1e-5)
    parser.add_argument("--min-chain-length", type=int, default=500)
    parser.add_argument("--max-gap", type=int, default=50)
    parser.add_argument("--simplify-interval", type=int, default=10)
    parser.add_argument("--full-simplify-interval", type=int, default=50)
    parser.add_argument("--burn-in", type=int, default=5)
    parser.add_argument("--gens", type=int, default=10)
    parser.add_argument(
        "--active", type=int, help="only this many of the founders' copies are competent (the rest dead)"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--quick", action="store_true", help="small cases, for a smoke test")
    args = parser.parse_args()
    if args.quick:
        args.copies, args.diploids, args.fixed_copies, args.fixed_diploids = [10, 30], [10, 20], 10, 10
        args.genome_length, args.burn_in, args.gens = 50_000, 2, 3
    print(
        "copies,diploids,s_per_generation,ms_crossover_per_birth,ms_TEs_per_birth,ms_rest_per_birth,competent_per_genome"
    )
    for num_copies in args.copies:
        run_case(num_copies, args.fixed_diploids, args)
    for diploids in args.diploids:
        if diploids != args.fixed_diploids or args.fixed_copies not in args.copies:
            run_case(args.fixed_copies, diploids, args)


if __name__ == "__main__":
    main()
