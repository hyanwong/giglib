"""
Time some core giglib operations. Each case is timed several times (``--repeats``),
writing one row per case, size and repeat to results/performance.csv (or the file
given by ``--output``). Use compare.py to compare two runs.

Example:
  python evaluation/performance.py
  python evaluation/performance.py --cases haplotypes --repeats 5 --output new.csv
  python evaluation/performance.py --memory --cases simplify_microsatellites

With --memory, each row also records the peak memory (in MB, of the memory traced by Python's
tracemalloc, which includes numpy arrays) while computing it, including what the case already
holds (e.g. the simulated graph). Tracing memory slows everything down, so the times of such a run
aren't comparable with others: it runs each case once, to results/performance_memory.csv.
"""

import argparse
import time
import tracemalloc

import common  # (also puts this checkout of giglib on the path)
import msprime
import wright_fisher

import giglib as gigl


def build_iedges(num_children, iedges_per_child, validate):
    """
    Add iedges for ``num_children`` children of one root, validating never ("none"),
    once at the end ("end"), after each child's iedges ("child"), or after every row
    ("row")
    """
    tables = gigl.Tables()
    tables.nodes.add_row(num_children + 1)
    for c in range(num_children):
        tables.nodes.add_row(num_children - c)  # in time order, as for a sorted table
    for child in range(1, num_children + 1):
        for k in range(iedges_per_child):
            tables.iedges.add_row(child, 0, child_left=10 * k, child_right=10 * (k + 1))
            if validate == "row":
                tables.validate()
        if validate == "child":
            tables.validate()
    if validate == "end":
        tables.validate()
    return tables


def case_add_iedges(size):
    """Microseconds per iedge to add iedges, with validation at different intervals"""
    num_children, per_child = size, 5
    for validate in ("none", "end", "child", "row"):
        seconds = common.best_time(lambda v=validate: build_iedges(num_children, per_child, v))
        yield {"variant": f"validate_{validate}", "size": size, "value": seconds / (num_children * per_child) * 1e6}


def case_haplotypes(size):
    """Milliseconds to decode the haplotype of each sample of a GIG from msprime"""
    ts = msprime.sim_ancestry(size, sequence_length=1e5, recombination_rate=1e-8, population_size=1e4, random_seed=1)
    ts = msprime.sim_mutations(ts, rate=1e-7, random_seed=1)
    gig = gigl.Graph.from_tree_sequence(ts)
    samples = gig.sample_nodes()
    seconds = common.best_time(lambda: [gig.haplotype(u) for u in samples])
    yield {"variant": "haplotype", "size": size, "value": seconds / len(samples) * 1e3}


def time_find_homology(tables, pairs, modes):
    """
    The mean time, in milliseconds per pair of genomes, of find_homology in each mode,
    and the mean number of records it returns
    """
    for mode in modes:
        seconds = common.best_time(lambda m=mode: [tables.find_homology(u, v, mode=m) for u, v in pairs])
        records = sum(len(tables.find_homology(u, v, mode=mode)) for u, v in pairs) / len(pairs)
        yield mode, seconds / len(pairs) * 1e3, records


def sample_pairs(gig, num_pairs=5):
    """Pairs of genomes in the last generation, from different individuals where possible"""
    samples = [int(u) for u in gig.sample_nodes(time=0).ids]
    return [(samples[2 * i], samples[2 * i + 3]) for i in range(num_pairs)]


def case_homology_microsatellites(size):
    """
    Milliseconds per pair of genomes for find_homology, in a forward simulation of 10
    diploids whose genomes (10 kb) differ only at 10 sparse microsatellites, after ``size``
    generations: the typical case, with few copies, but a deep graph
    """
    from giglib.tools.simulation.microsatellites_forward import DTWF_microsatellite_sim

    loci = [(x, 2, 10) for x in range(500, 10000, 1000)]
    sim = DTWF_microsatellite_sim(loci, mutation_rate=0.01, min_chain_length=1000, max_gap=50)
    gig = sim.run(num_diploids=10, seq_lens=[10000], gens=size, random_seed=1)
    for mode, ms, records in time_find_homology(
        gig.tables, sample_pairs(gig), ["first_mrca", "closest_homologues", "all"]
    ):
        yield {"variant": mode, "size": size, "value": ms, "records": records}


def case_microsatellites_population_size(size):
    """
    Milliseconds per generation to simulate ``size`` diploids for 20 generations, with the
    forward simulator of microsatellites (as in homology_microsatellites, which finds the
    homology between the parents at every meiosis), and milliseconds per pair of genomes
    for find_homology at the end
    """
    import time

    from giglib.tools.simulation.microsatellites_forward import DTWF_microsatellite_sim

    loci = [(x, 2, 10) for x in range(500, 10000, 1000)]
    generations = 20
    sim = DTWF_microsatellite_sim(loci, mutation_rate=0.01, min_chain_length=1000, max_gap=50)
    start = time.perf_counter()
    gig = sim.run(num_diploids=size, seq_lens=[10000], gens=generations, random_seed=1)
    yield {
        "variant": "simulation_per_generation",
        "size": size,
        "value": (time.perf_counter() - start) / generations * 1e3,
    }
    for mode, ms, records in time_find_homology(
        gig.tables, sample_pairs(gig), ["first_mrca", "closest_homologues", "all"]
    ):
        yield {"variant": f"find_homology_{mode}_per_pair", "size": size, "value": ms, "records": records}


def case_microsatellites_centromere(size):
    """
    Milliseconds per generation to simulate 10 diploids for 20 generations, as in
    microsatellites_population_size, but with a centromere of ``size`` units of 10
    positions (none if 0), which changes by a mean of 2 units with probability 0.1 per
    meiosis. All the centromere's units are homologous to each other, so the homology
    between two parents includes a grid of n * n records for centromeres of n units. Also
    milliseconds per pair of genomes for find_homology at the end, in the simulation's own
    tables (which, unlike the output graph, keep the founders' common ancestor, through
    which the founders' units are homologous)
    """
    from giglib.tools.simulation.microsatellites_forward import DTWF_microsatellite_sim

    loci = [(x, 2, 10) for x in range(500, 10000, 1000)]
    generations = 20
    latest = {}  # only the latest simulator, kept for the measurements of homology below

    def simulate():
        # A fresh simulator each time, with the same seed, so each run is the same (the
        # previous one is dropped first, so that --memory measures one simulation)
        latest.clear()
        sim = DTWF_microsatellite_sim(
            loci,
            mutation_rate=0.01,
            min_chain_length=1000,
            max_gap=50,
            centromere=(5050, 10, size) if size > 0 else None,
            centromere_rate=0.1,
            centromere_mean_units=2,
        )
        sim.run(num_diploids=10, seq_lens=[10000], gens=generations, random_seed=1)
        latest["simulator"] = sim

    seconds = common.best_time(simulate)
    yield {"variant": "simulation_per_generation", "size": size, "value": seconds / generations * 1e3}
    sim = latest["simulator"]
    sim.tables.validate()  # the last generation
    samples = [u for u, node in enumerate(sim.tables.nodes) if node.time == 0]
    pairs = [(samples[2 * i], samples[2 * i + 3]) for i in range(5)]
    for mode, ms, records in time_find_homology(sim.tables, pairs, ["first_mrca", "closest_homologues"]):
        yield {"variant": f"find_homology_{mode}_per_pair", "size": size, "value": ms, "records": records}


def case_genome_length(size):
    """
    Seconds for each stage of a forward simulation of a chromosome of ``size`` kb, with a
    microsatellite every 2 kb (about the density in the human genome, with repeat units of
    1 to 4 positions), starting from 10 diploid founders simulated backward with msprime
    (#290): simulating the founders with msprime, converting them to a GIG (with
    ``indels.from_tree_sequence``), and each generation of the forward simulation (of 10
    diploids, continued with ``run_from_graph``, placing crossovers by sampling, and also by
    listing every allowed crossover, which finds all the homology between the two parents of
    each meiosis); then seconds per pair of genomes for
    find_homology, and to simplify and to sample_resolve, at the end. This is step 1 of
    #294: what grows with the genome length. (Each stage is timed once per repeat, as the
    largest sizes are slow.)
    """
    from giglib.tools import indels
    from giglib.tools.simulation.microsatellites_backward import microsatellites_tree_sequence
    from giglib.tools.simulation.microsatellites_forward import DTWF_microsatellite_sim

    length = size * 1000
    microsatellites = {x: 1 + i % 4 for i, x in enumerate(range(1000, length, 2000))}  # position: unit length
    generations = 2

    start = time.perf_counter()
    ts = microsatellites_tree_sequence(
        10,
        length,
        [(x, "N" * unit) for x, unit in microsatellites.items()],
        max_units=20,
        population_size=1e4,
        recombination_rate=1e-8,
        mutation_rate=1e-4,
        random_seed=1,
    )
    counts = {"microsatellites": len(microsatellites), "trees": ts.num_trees}
    yield {"variant": "msprime", "size": size, "value": time.perf_counter() - start, **counts}

    start = time.perf_counter()
    founders = indels.from_tree_sequence(ts, microsatellites=microsatellites)
    seconds = time.perf_counter() - start
    yield {"variant": "conversion", "size": size, "value": seconds, "iedges": len(founders.iedges), **counts}
    del founders

    # The founders are converted once (with run_from_tree_sequence, for no generations, which
    # also finds their microsatellites), and continued with run_from_graph, whose time for the
    # generations is the rest, beyond that of running it for no generations (copying the
    # tables and building the output graph). Crossovers are placed by sampling, and also by
    # listing every allowed crossover, for comparison
    converter = DTWF_microsatellite_sim([], mutation_rate=1e-3, min_chain_length=1000, max_gap=100)
    founders = converter.run_from_tree_sequence(ts, microsatellites, 0, random_seed=1)
    loci = dict(converter.loci)
    start = time.perf_counter()
    converter.run_from_graph(founders, loci, 0, random_seed=1)
    fixed = time.perf_counter() - start
    for sample_crossovers in (True, False):
        sim = DTWF_microsatellite_sim(
            [], mutation_rate=1e-3, min_chain_length=1000, max_gap=100, sample_crossovers=sample_crossovers
        )
        # Sampling is fast, so needs more generations for them to outweigh the fixed costs
        gens = 10 if sample_crossovers else generations
        start = time.perf_counter()
        result = sim.run_from_graph(founders, loci, gens, random_seed=1)
        if gens == generations:
            gig = result
        yield {
            "variant": "simulation_per_generation" if sample_crossovers else "simulation_per_generation_listing",
            "size": size,
            "value": (time.perf_counter() - start - fixed) / gens,
            **counts,
        }

    pairs = sample_pairs(gig)
    for mode in ["first_mrca", "closest_homologues"]:
        start = time.perf_counter()
        records = sum(len(gig.find_homology(u, v, mode=mode)) for u, v in pairs)
        yield {
            "variant": f"find_homology_{mode}_per_pair",
            "size": size,
            "value": (time.perf_counter() - start) / len(pairs),
            "records": records / len(pairs),
            **counts,
        }

    samples = gig.sample_nodes(time=0).ids
    start = time.perf_counter()
    simplified = gig.simplify(samples)
    yield {
        "variant": "simplify",
        "size": size,
        "value": time.perf_counter() - start,
        "nodes_before": len(gig.nodes),
        "nodes_after": len(simplified.nodes),
        **counts,
    }

    tables = gig.dump_tables()
    start = time.perf_counter()
    tables.sample_resolve()
    yield {
        "variant": "sample_resolve",
        "size": size,
        "value": time.perf_counter() - start,
        "iedges_before": len(gig.iedges),
        "iedges_after": len(tables.iedges),
        **counts,
    }


def case_population_size(size):
    """
    Seconds for each stage of a forward simulation of ``size`` diploids with genomes of
    50 Mb, with a microsatellite every 2 kb, starting from ``size`` diploid founders simulated
    backward with msprime (with Ne = 10^4, and the realistic rate of 10^-4 changes per
    microsatellite per generation, both backward and forward), with small indels at 10^-9 per
    position per generation (``add_indels``, with its default lengths): simulating the founders,
    converting them to a GIG, each generation of the forward simulation (5 generations,
    continued with ``run_from_graph``, placing crossovers by sampling), and the same per
    meiosis, and simplifying the result with respect to its last generation, both fully and with
    a horizon at the founders (restricted simplification, so that their history isn't re-traced). This is what
    limits realistic population sizes (see #294). As in ``genome_length``, each stage is timed
    once per repeat, rather than with ``best_time``, as the stages are slow and each depends on
    the last; use ``--repeats`` for more measurements.
    """
    from giglib.tools.simulation.indels_backward import add_indels
    from giglib.tools.simulation.microsatellites_backward import microsatellites_tree_sequence
    from giglib.tools.simulation.microsatellites_forward import DTWF_microsatellite_sim

    length = 50_000_000
    microsatellites = {x: 1 + i % 4 for i, x in enumerate(range(1000, length, 2000))}  # position: unit length
    generations = 5
    params = {"mutation_rate": 1e-4, "min_chain_length": 1000, "max_gap": 100, "sample_crossovers": True}

    start = time.perf_counter()
    ts = microsatellites_tree_sequence(
        size,
        length,
        [(x, "N" * unit) for x, unit in microsatellites.items()],
        max_units=20,
        population_size=1e4,
        recombination_rate=1e-8,
        mutation_rate=1e-4,
        random_seed=1,
    )
    ts = add_indels(ts, 1e-9, microsatellites=microsatellites, random_seed=1)
    counts = {"trees": ts.num_trees, "edges": ts.num_edges, "sites": ts.num_sites}
    yield {"variant": "msprime", "size": size, "value": time.perf_counter() - start, **counts}

    converter = DTWF_microsatellite_sim([], **params)
    start = time.perf_counter()
    founders = converter.run_from_tree_sequence(ts, microsatellites, 0, random_seed=1)
    yield {
        "variant": "conversion",
        "size": size,
        "value": time.perf_counter() - start,
        "iedges": len(founders.iedges),
        **counts,
    }
    loci = dict(converter.loci)

    # Only the generations are timed: the simulation is set up with no generations, and then
    # run one generation at a time, as run_more() does (without its fixed costs of copying
    # the tables and building the output graph, which are larger at this size)
    sim = DTWF_microsatellite_sim([], **params)
    sim.run_from_graph(founders, loci, 0, random_seed=1)
    sim.tables.change_times(generations)
    start = time.perf_counter()
    for time_ago in reversed(range(generations)):
        sim.new_population(time_ago, size=size)
    per_generation = (time.perf_counter() - start) / generations
    sim.tables.sort()
    gig = sim.tables.graph()
    yield {"variant": "simulation_per_generation", "size": size, "value": per_generation, **counts}
    yield {"variant": "simulation_per_meiosis", "size": size, "value": per_generation / (2 * size), **counts}

    samples = gig.sample_nodes(time=0).ids
    start = time.perf_counter()
    simplified = gig.simplify(samples)
    yield {
        "variant": "simplify",
        "size": size,
        "value": time.perf_counter() - start,
        "iedges_before": len(gig.iedges),
        "iedges_after": len(simplified.iedges),
        **counts,
    }
    # Restricted simplification, with a horizon at the founders, so that their
    # msprime-generated history isn't re-traced
    start = time.perf_counter()
    simplified = gig.simplify(samples, horizon=generations)
    yield {
        "variant": "simplify_horizon",
        "size": size,
        "value": time.perf_counter() - start,
        "iedges_before": len(gig.iedges),
        "iedges_after": len(simplified.iedges),
        **counts,
    }


def case_homology_single_origin(size):
    """
    Milliseconds per pair of genomes for find_homology, in a simulation of 20 genomes grown
    from a single base pair over ``size`` generations: the extreme case, in which everything
    is homologous, through many copies
    """
    from giglib.tools.simulation.single_origin import sim_single_origin

    gig = sim_single_origin(20, size, duplication_rate=0.05, deletion_rate=0.02, mean_length=10, random_seed=1)
    for mode, ms, records in time_find_homology(
        gig.tables, sample_pairs(gig), ["first_mrca", "closest_homologues", "all"]
    ):
        yield {"variant": mode, "size": size, "value": ms, "records": records}


def simplified_rows(gig, size):
    """
    Rows for simplifying a GIG with respect to its genomes in the last generation:
    milliseconds to simplify (with the number of nodes before and after), and then
    milliseconds per pair of genomes for find_homology in the simplified GIG, for the same
    pairs as in the unsimplified cases (so the two can be compared)
    """
    samples = [int(u) for u in gig.sample_nodes(time=0).ids]
    seconds = common.best_time(lambda: gig.simplify(samples))
    tables = gig.tables.copy()
    node_map = tables.simplify(samples)
    yield {
        "variant": "simplify",
        "size": size,
        "value": seconds * 1e3,
        "nodes_before": len(gig.nodes),
        "nodes_after": len(tables.nodes),
    }
    pairs = [(int(node_map[u]), int(node_map[v])) for u, v in sample_pairs(gig)]
    for mode, ms, records in time_find_homology(tables, pairs, ["first_mrca", "closest_homologues", "all"]):
        yield {"variant": f"find_homology_{mode}_per_pair", "size": size, "value": ms, "records": records}


def case_simplify_microsatellites(size):
    """
    As homology_microsatellites, but simplifying the GIG before finding homology
    """
    from giglib.tools.simulation.microsatellites_forward import DTWF_microsatellite_sim

    loci = [(x, 2, 10) for x in range(500, 10000, 1000)]
    sim = DTWF_microsatellite_sim(loci, mutation_rate=0.01, min_chain_length=1000, max_gap=50)
    gig = sim.run(num_diploids=10, seq_lens=[10000], gens=size, random_seed=1)
    yield from simplified_rows(gig, size)


def case_simplify_single_origin(size):
    """
    As homology_single_origin, but simplifying the GIG before finding homology
    """
    from giglib.tools.simulation.single_origin import sim_single_origin

    gig = sim_single_origin(20, size, duplication_rate=0.05, deletion_rate=0.02, mean_length=10, random_seed=1)
    yield from simplified_rows(gig, size)


def case_tskit_comparison(size):
    """
    Milliseconds per generation for a forward simulation of ``size`` haploid genomes of
    10 kb over 100 generations, with a crossover in half the children, and no structural
    variants, simplified every 10 generations: in tskit, in giglib with crossovers at
    random coordinates, and in giglib checking each crossover against the parents'
    homology (see wright_fisher.py). Each row also has the milliseconds per generation spent
    on the tables, on crossovers and on simplifying. All three must give the same genealogy.
    (Each simulation is timed once per repeat, as it is slow.)
    """
    generations = 100
    results = {}
    for variant in wright_fisher.VARIANTS:
        start = time.perf_counter()
        ts, seconds = wright_fisher.simulate(
            variant, size, 10_000, generations, recombination_rate=0.5, simplify_interval=10, random_seed=1
        )
        total = time.perf_counter() - start
        results[variant] = ts
        # Each row straight after its simulation, so that --memory measures that simulation
        yield {
            "variant": variant,
            "size": size,
            "value": total / generations * 1e3,
            **{f"{part}_ms": value / generations * 1e3 for part, value in seconds.items()},
        }
    for variant in wright_fisher.VARIANTS[1:]:
        if not wright_fisher.same_genealogy(results["tskit"], results[variant]):
            raise AssertionError(f"{variant} gives a different genealogy from tskit")


def scaling_rows(size, population_size, generations):
    """
    Microseconds per meiosis (one per child) for the Wright-Fisher simulation of
    tskit_comparison (genomes of 10 kb, a crossover in half the children, simplified every
    10 generations), in each variant, with the microseconds per meiosis spent on the
    tables, on crossovers and on simplifying
    """
    meioses = population_size * generations
    for variant in wright_fisher.VARIANTS:
        start = time.perf_counter()
        _, seconds = wright_fisher.simulate(
            variant,
            population_size,
            10_000,
            generations,
            recombination_rate=0.5,
            simplify_interval=10,
            random_seed=1,
        )
        total = time.perf_counter() - start
        yield {
            "variant": variant,
            "size": size,
            "value": total / meioses * 1e6,
            **{f"{part}_us": value / meioses * 1e6 for part, value in seconds.items()},
        }


def case_scaling_population(size):
    """
    How the cost per meiosis grows with the population size (``size`` haploid genomes),
    over 20 generations (see scaling_rows). Together with scaling_depth, this is for
    extrapolating to large populations (see extrapolate.py), which would take too long to
    simulate here. (Each simulation is timed once per repeat, as it is slow.)
    """
    yield from scaling_rows(size, size, 20)


def case_scaling_depth(size):
    """
    How the cost per meiosis grows with the depth of the graph: 100 haploid genomes over
    ``size`` generations (see scaling_rows). With periodic simplification, the depth stops
    growing at about the time to the most recent common ancestor of the population (about
    2N generations for N haploid genomes), so in a large population at equilibrium the
    graph is much deeper than in scaling_population. (Each simulation is timed once per
    repeat, as it is slow.)
    """
    yield from scaling_rows(size, 100, size)


CASES = {
    # name: (function, unit, sizes, quick sizes)
    "add_iedges": (case_add_iedges, "us_per_iedge", [2000], [100]),
    "haplotypes": (case_haplotypes, "ms_per_haplotype", [50], [5]),
    "homology_microsatellites": (case_homology_microsatellites, "ms_per_pair", [20, 40, 80], [10]),
    "microsatellites_population_size": (case_microsatellites_population_size, "ms", [10, 50, 100], [10]),
    "microsatellites_centromere": (case_microsatellites_centromere, "ms", [0, 10, 20, 40], [5]),
    "genome_length": (case_genome_length, "s", [1000, 5000], [100]),
    "population_size": (case_population_size, "s", [10, 30, 100], [2]),
    "homology_single_origin": (case_homology_single_origin, "ms_per_pair", [100, 200, 400], [50]),
    "simplify_microsatellites": (case_simplify_microsatellites, "ms", [20, 40, 80], [10]),
    "simplify_single_origin": (case_simplify_single_origin, "ms", [100, 200, 400], [50]),
    "tskit_comparison": (case_tskit_comparison, "ms_per_generation", [20, 50, 100], [10]),
    "scaling_population": (case_scaling_population, "us_per_meiosis", [100, 300, 1000], [30]),
    "scaling_depth": (case_scaling_depth, "us_per_meiosis", [20, 60, 180], [10]),
}

# Extra sizes, run with --large, for cases that are too slow to run at these sizes by default
LARGE_SIZES = {"scaling_population": [3000], "scaling_depth": [540], "genome_length": [50000], "population_size": [300]}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--output", help="Output CSV name in results/ (default performance.csv)")
    p.add_argument("--quick", action="store_true", help="Tiny smoke-test sizes, written to performance_quick.csv")
    p.add_argument("--large", action="store_true", help="Also run the extra sizes in LARGE_SIZES (slow)")
    p.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        help="Run these sizes instead of each case's own (e.g. --cases genome_length --sizes 1000 10000), "
        "written to performance_sizes.csv by default",
    )
    p.add_argument(
        "--memory",
        action="store_true",
        help="Also record the peak memory of each row, with tracemalloc, which slows everything down, so the "
        "times aren't comparable with other runs: run once, written to performance_memory.csv",
    )
    args = p.parse_args()
    if args.repeats < 1:
        p.error("--repeats must be at least 1")
    if args.sizes and (args.quick or args.large):
        p.error("--sizes can't be used with --quick or --large")
    if args.quick or args.memory:
        args.repeats = 1
    # Runs with other sizes get their own default, so as not to overwrite the reference
    if args.quick:
        default = "performance_quick.csv"
    elif args.memory:
        default = "performance_memory.csv"
    elif args.sizes:
        default = "performance_sizes.csv"
    else:
        default = "performance.csv"
    output = args.output or default
    if args.memory:
        tracemalloc.start()

    prov = common.provenance()
    rows = []
    for name in args.cases:
        func, unit, sizes, quick_sizes = CASES[name]
        if args.sizes:
            sizes = args.sizes
        elif args.quick:
            sizes = quick_sizes
        elif args.large:
            sizes = sizes + LARGE_SIZES.get(name, [])
        for size in sizes:
            for repeat in range(args.repeats):
                case_rows = func(size)
                while True:
                    if args.memory:
                        # The peak while computing this row, including what the case already holds
                        tracemalloc.reset_peak()
                    try:
                        row = next(case_rows)
                    except StopIteration:
                        break
                    memory = ""
                    if args.memory:
                        row["peak_memory_mb"] = tracemalloc.get_traced_memory()[1] / 1e6
                        memory = f", peak memory {row['peak_memory_mb']:.3g} MB"
                    rows.append({"case": name, **row, "unit": unit, "repeat": repeat, **prov})
                    print(f"{name} {row['variant']} (size {size}): {row['value']:.3g} {unit}{memory}")
    print("Written to", common.write_csv(rows, output))


if __name__ == "__main__":
    main()
