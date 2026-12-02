"""
A backward-time simulator of microsatellites, which lays them on a genealogy simulated with
msprime.
"""

import numpy as np


def microsatellites_tree_sequence(
    num_diploids,
    sequence_length,
    loci,
    *,
    max_units,
    population_size,
    recombination_rate,
    mutation_rate,
    model=None,
    random_seed=None,
):
    """
    Simulate a genealogy with msprime, and lay microsatellites on it, using msprime's
    stepwise mutation model (``msprime.SMM``), in which the alleles are numbers of repeats,
    between 1 and ``max_units``. Every locus gets a site, even if it has no mutations (with
    an ancestral number of repeats from the model's distribution at the root), so that the
    result can be converted to a GIG with :func:`giglib.tools.indels.from_tree_sequence`
    (with ``microsatellites``), or continued forward in time with
    :meth:`~giglib.tools.simulation.microsatellites_forward.DTWF_microsatellite_sim.run_from_tree_sequence`.
    Other sites (e.g. indels, as alleles with gaps) can be added to it, e.g. small indels
    with :func:`~giglib.tools.simulation.indels_backward.add_indels`.

    This needs msprime, which is not a requirement of giglib itself.

    :param int num_diploids: The number of diploid samples
    :param int sequence_length: The length of the sequence simulated by msprime, in which
        each microsatellite occupies a single position
    :param list loci: The microsatellites, as a list of ``(position, motif)`` tuples, e.g.
        ``(100, "AT")``, with positions in the sequence simulated by msprime
    :param int max_units: The largest number of repeats at any locus
    :param float population_size: The population size, passed to ``msprime.sim_ancestry``
    :param float recombination_rate: The recombination rate, passed to
        ``msprime.sim_ancestry``
    :param float mutation_rate: The rate at which a locus gains or loses a repeat
    :param model: The ancestry model, passed to ``msprime.sim_ancestry`` (default:
        the coalescent)
    :param int random_seed: The random seed
    :return: A tree sequence, with a site at each locus
    :rtype: tskit.TreeSequence
    """
    import msprime

    loci = sorted(loci)
    positions = [position for position, _ in loci]
    if len(set(positions)) != len(positions) or any(not 0 <= p < sequence_length for p in positions):
        raise ValueError("Microsatellite positions must be distinct, and within the sequence")
    if max_units < 2:
        raise ValueError("max_units must be at least 2, so that the number of repeats can change")
    rng = np.random.default_rng(random_seed)
    ancestry_seed, mutation_seed = rng.integers(1, 2**31, size=2)
    ts = msprime.sim_ancestry(
        num_diploids,
        sequence_length=sequence_length,
        population_size=population_size,
        recombination_rate=recombination_rate,
        model=model,
        random_seed=ancestry_seed,
    )
    # Mutations only at the microsatellites
    breaks = sorted({0, sequence_length, *positions, *(p + 1 for p in positions)})
    position_set = set(positions)
    rates = [mutation_rate if left in position_set else 0 for left in breaks[:-1]]
    model = msprime.SMM(lo=1, hi=max_units)
    ts = msprime.sim_mutations(
        ts, rate=msprime.RateMap(position=breaks, rate=rates), model=model, random_seed=mutation_seed
    )
    # msprime only makes sites where there are mutations: a locus with none still needs
    # its (ancestral) number of repeats, from the model's root distribution
    tables = ts.dump_tables()
    mutated = {int(site.position) for site in ts.sites()}
    for position in positions:
        if position not in mutated:
            num_units = rng.choice(model.alleles, p=model.root_distribution)
            tables.sites.add_row(position=position, ancestral_state=str(num_units))
    tables.sort()
    return tables.tree_sequence()


def sim_microsatellites_backward(num_diploids, sequence_length, loci, **kwargs):
    """
    Simulate microsatellites backward in time, and return the result as a GIG (see
    :issue:`202`). As changes in the length of microsatellites don't affect where
    crossovers can happen (see :ref:`sec_design_homology`), the genealogy is independent of
    them (:issue:`93`): so it is simulated with msprime, and the microsatellites are then
    laid on top (see :func:`microsatellites_tree_sequence`, which takes the same
    parameters), and converted with :func:`giglib.tools.indels.from_tree_sequence`, which
    writes each microsatellite out as repeats and gaps, so that changes in the number of
    repeats become changes in the coordinates of the genomes. Positions outside the
    microsatellites have unknown states.

    Unlike in
    :class:`~giglib.tools.simulation.microsatellites_forward.DTWF_microsatellite_sim`,
    whose gained repeats are copies of a neighbouring repeat, the genealogy doesn't record
    which repeat was copied, so all the repeats of a microsatellite are copies of a single
    unit in a node at time +inf (see :func:`giglib.tools.indels.from_tree_sequence`).

    This needs msprime, which is not a requirement of giglib itself.

    :return: A GIG
    :rtype: giglib.Graph
    """
    from giglib.tools import indels

    ts = microsatellites_tree_sequence(num_diploids, sequence_length, loci, **kwargs)
    return indels.from_tree_sequence(ts, microsatellites=dict(loci))
