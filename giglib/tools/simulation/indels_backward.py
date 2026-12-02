"""
A backward-time simulator of small insertions and deletions (indels), which lays them on a
genealogy simulated with msprime (see :issue:`216`).
"""

import numpy as np

GAP = "-"
UNKNOWN = "N"


def add_indels(
    ts, rate, *, microsatellites=None, deletion_fraction=0.6, length_exponent=1.8, max_length=50, random_seed=None
):
    """
    Return a copy of a tree sequence with small indels laid on its genealogy, as sites whose
    alleles have gaps (see :ref:`sec_tools_indels`), so that it can be converted to a GIG
    with :func:`giglib.tools.indels.from_tree_sequence`. Indels are placed by msprime, at
    ``rate`` per position per generation, as for SNPs, each with a length from a power law
    (truncated at ``max_length``) and an equal length in every genome's coordinates, so
    each is a single site with one mutation:

    - a deletion of ``L`` positions has the ancestral state ``N`` repeated ``L`` times (the
      bases are unknown), and the derived state ``L`` gaps;
    - an insertion of ``L`` positions has ``L`` gaps as its ancestral state, and the
      derived state ``N`` repeated ``L`` times. Its positions are not in the ancestral
      genome, so genomes without it are shorter than the sequence by its length.

    An indel is dropped if it would overlap another site (e.g. a microsatellite, from
    :func:`~giglib.tools.simulation.microsatellites_backward.microsatellites_tree_sequence`,
    or another indel), run past a tree boundary, or past the end of the sequence (as the
    reference coordinates of a site must all be in one tree), or if msprime places more
    than one mutation at its position. These are rare at realistic rates. Indels are
    independent of each other, so a later one can't be nested within an earlier one.

    Indels don't affect where crossovers happen (as long as homology is chained across
    small gaps), so the genealogy doesn't depend on them (see :issue:`93`). Indels longer
    than ``max_length`` are better treated as structural variants.

    This needs msprime, which is not a requirement of giglib itself.

    :param tskit.TreeSequence ts: The genealogy, with any sites it has (which are kept)
    :param float rate: The rate of indels, per position per generation. In humans this is
        roughly 10^-9, about a tenth of the rate of SNPs, but many of those are at
        microsatellites and homopolymers, which may be simulated separately
    :param microsatellites: The positions of the sites of ``ts`` that are microsatellites
        (e.g. a dict whose keys are their positions, as given to
        :func:`giglib.tools.indels.from_tree_sequence`), each of which occupies a single
        position, whatever the length of its alleles (numbers of repeats). Other sites
        occupy the length of their alleles
    :param float deletion_fraction: The fraction of indels that are deletions
    :param float length_exponent: The exponent ``a`` of the power law of indel lengths:
        the probability of length ``L`` is proportional to ``L**-a``, for ``L`` from 1 to
        ``max_length``. The default of 1.8, with a ``max_length`` of 50, gives a mean
        length of about 3.6, and about 55% of indels of length 1
    :param int max_length: The longest indel
    :param int random_seed: The random seed
    :return: A tree sequence, with a site for each indel
    :rtype: tskit.TreeSequence
    """
    import msprime

    if not 0 <= deletion_fraction <= 1:
        raise ValueError("deletion_fraction must be between 0 and 1")
    if max_length < 1:
        raise ValueError("max_length must be at least 1")
    rng = np.random.default_rng(random_seed)
    # msprime places the indels, as mutations on the genealogy alone
    genealogy = ts.dump_tables()
    genealogy.sites.clear()
    genealogy.mutations.clear()
    placed = msprime.sim_mutations(
        genealogy.tree_sequence(),
        rate=rate,
        model=msprime.BinaryMutationModel(),
        discrete_genome=True,
        random_seed=rng.integers(1, 2**31),
    )
    lengths = np.arange(1, max_length + 1)
    weights = lengths.astype(float) ** -length_exponent
    length = rng.choice(lengths, size=placed.num_sites, p=weights / weights.sum())
    is_deletion = rng.random(placed.num_sites) < deletion_fraction

    # Where the existing sites are, as sorted, non-overlapping intervals
    tables = ts.dump_tables()
    site_start = tables.sites.position
    site_end = site_start + np.diff(tables.sites.ancestral_state_offset)
    if microsatellites is not None:
        is_microsatellite = np.isin(site_start, list(microsatellites))
        site_end[is_microsatellite] = site_start[is_microsatellite] + 1
    breakpoints = ts.breakpoints(as_array=True)
    last_end = -1  # of the indels added so far, which are in order of position
    for site in placed.sites():
        start = int(site.position)
        end = start + int(length[site.id])
        # An existing site starting before the end of the indel must end at or before its start
        i = np.searchsorted(site_start, end)
        overlaps = (i > 0 and site_end[i - 1] > start) or last_end > start
        # The first breakpoint after the start must be at or after the end
        crosses = breakpoints[np.searchsorted(breakpoints, start, side="right")] < end
        if len(site.mutations) != 1 or overlaps or crosses:
            continue
        (mutation,) = site.mutations
        num = end - start
        ancestral, derived = (UNKNOWN * num, GAP * num) if is_deletion[site.id] else (GAP * num, UNKNOWN * num)
        new_site = tables.sites.add_row(position=start, ancestral_state=ancestral)
        tables.mutations.add_row(site=new_site, node=mutation.node, time=mutation.time, derived_state=derived)
        last_end = end
    tables.sort()
    tables.build_index()
    tables.compute_mutation_parents()
    return tables.tree_sequence()
