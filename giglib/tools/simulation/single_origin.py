"""
A forward-time simulator of a population of haploid genomes that grows from a single genome,
one base pair long, by clonal reproduction, with tandem duplications and deletions that
change the lengths of the genomes. Every position of every genome then descends from the
one base, so all positions are homologous to each other at some level. See
:ref:`sec_tools_simulation_single_origin`, and :issue:`221` for the plan.

**For empirical checks of algorithms** (e.g. in tests, or when checking a design against
simulations): the simulator records the true events in each child's node metadata (see
:func:`sim_single_origin`), so what an algorithm finds from the graph can be compared with
what happened. Useful facts:

- Without ``simplify_interval``, the full history is kept: every genome of every generation is
  a node, at time ``generations`` (the single founder) down to 0 (the samples, the only nodes
  flagged as samples). Each child's iedges come from one generation back, so a node's parents
  are the genomes it was copied from.
- A child with a ``"duplication"`` event has two iedges whose parent intervals overlap in the
  same parent (the copy and its original), so it is the duplication node of that tandem
  duplication. A child with a ``"crossover"`` event has two parents; whether the crossover was
  unequal (changing the number of copies) isn't recorded, as the simulator doesn't know which
  copies are allelic.
- With ``recombination_rate`` (and ``min_chain_fraction``, to let short genomes recombine),
  crossovers between copies that aren't allelic happen naturally, giving duplications by unequal
  crossing-over: children with two positions descending from the same position of their
  parents' common ancestor, but from different parents.
- Node metadata is kept by :meth:`giglib.Tables.simplify`, so the events of the genomes that
  are kept survive simplification.
"""

import numpy as np

import giglib as gigl
from giglib import provenance
from giglib.tools import recombination


def sim_single_origin(
    population_size,
    generations,
    *,
    duplication_rate,
    deletion_rate,
    mean_length=20,
    target_length=None,
    fitness_width=None,
    recombination_rate=0,
    min_chain_length=None,
    max_gap=None,
    min_chain_fraction=None,
    simplify_interval=None,
    random_seed=None,
):
    """
    Simulate a population of haploid genomes, starting from a single genome of length 1.
    The population doubles in size each generation until it reaches ``population_size``,
    and then stays at that size. Each genome in a generation is the child of a genome
    chosen at random from the previous one (a Wright-Fisher model), and copies it, except
    that it has a tandem duplication with probability ``duplication_rate``, or else a
    deletion with probability ``deletion_rate``. A duplication copies a stretch of the
    parent's genome, and puts the copy straight after it. A deletion removes a stretch, but
    never the whole genome (so a genome of length 1 can't have one). The length of the
    stretch is drawn from a geometric distribution with mean ``mean_length``, and redrawn
    if longer than the parent's genome (or one less, for a deletion). Capping it instead
    would make a deletion of most of a short genome common, and leave many genomes with a
    single position.

    If ``target_length`` is given, there is stabilising selection on genome length: a genome
    of length ``n`` has fitness ``exp(-(n - target_length)² / (2 fitness_width²))``, and
    parents are chosen in proportion to their fitness. Otherwise (the default) there is no
    selection, and every genome is equally likely to be a parent.

    With probability ``recombination_rate``, a child has two parents (chosen in the same
    way, and distinct), and its genome is the start of one and the end of the other, joined
    at a crossover. As in :class:`~giglib.tools.simulation.microsatellites_forward.DTWF_microsatellite_sim`,
    a crossover is only placed in a chain of homology between the parents that spans at
    least ``min_chain_length`` positions of the first, whose blocks are separated by gaps of at most
    ``max_gap`` positions, between two positions of a block in the same orientation in both
    parents (chosen uniformly from all such places). If there is none, the child has the
    first parent only. With ``min_chain_fraction``, a chain is also long enough if it covers
    at least that fraction of the shorter parent's genome, so that short genomes (e.g. early
    on, without selection to make them grow) can recombine. This is for testing: as short
    chains are less likely to be allelic, it gives many unequal crossovers between short
    genomes, so it isn't meant for simulations with any biological realism. A recombinant
    child can also have a duplication or deletion, as above. A crossover in a chain between
    copies that aren't allelic (e.g. where a copy was lost in one parent) is unequal, and
    changes the number of copies.

    Finding homology between the parents at every crossover traces them back through the
    graph, which grows by ``population_size`` genomes every generation. So with
    ``simplify_interval``, the tables are simplified (see :meth:`giglib.Tables.simplify`)
    with respect to the current generation every ``simplify_interval`` generations, and
    with respect to the last generation at the end. As simplifying doesn't change the
    homology between the genomes that are kept, this gives the same genomes as not
    simplifying (and simplifying at the end), only faster.

    No mutations are added, so the genomes have no sequence, but their homology is recorded
    by the iedges.

    The events of each child are recorded in its node metadata, as a dict (empty if it is a
    plain copy of one parent), with any of these keys, whose values are lists (rather than
    tuples, so that the GIG can be saved: see :meth:`giglib.Tables.dump`):

    - ``"crossover"``: ``[break_in_first_parent, break_in_second_parent]``, the positions
      after the break in each parent's genome (the child inherits the first parent before its
      break, and the second parent from its break);
    - ``"duplication"`` or ``"deletion"``: ``[start, length]``, the stretch that was copied
      (and put straight after itself) or removed, in the coordinates of the genome the child
      inherits (after any crossover).

    :param int population_size: The number of genomes in each generation, once the
        population has grown
    :param int generations: The number of generations. The single genome at the start is
        at this time, and the last generation, which are the samples, at time 0
    :param float duplication_rate: The probability that a child has a duplication
    :param float deletion_rate: The probability that a child has a deletion (if it has no
        duplication)
    :param float mean_length: The mean length of a duplication or deletion
    :param float target_length: The genome length favoured by selection, or None (default)
        for no selection
    :param float fitness_width: How fast fitness falls away from ``target_length``: the
        standard deviation of the Gaussian fitness function (needed if ``target_length`` is
        given)
    :param float recombination_rate: The probability that a child has two parents (default 0)
    :param int min_chain_length: The shortest chain of homology in which a crossover can be
        placed (needed if ``recombination_rate`` is not 0)
    :param int max_gap: The largest gap between consecutive blocks of a chain (needed if
        ``recombination_rate`` is not 0)
    :param float min_chain_fraction: If given, a chain is also long enough if it covers at
        least this fraction of the shorter parent's genome (for testing: see above)
    :param int simplify_interval: If given, simplify the tables every this many generations,
        and at the end (default None: don't simplify)
    :param int random_seed: The random seed
    :return: A GIG
    :rtype: giglib.Graph
    """
    # The arguments, for the provenance record (first, so that locals() holds nothing else)
    arguments = dict(locals())
    if population_size < 1 or generations < 1:
        raise ValueError("The population size and number of generations must be at least 1")
    if not (0 <= duplication_rate <= 1 and 0 <= deletion_rate <= 1):
        raise ValueError("The rates of duplication and deletion must be between 0 and 1")
    if duplication_rate + deletion_rate > 1:
        raise ValueError("The rates of duplication and deletion can't add up to more than 1")
    if (target_length is None) != (fitness_width is None):
        raise ValueError("Selection needs both a target_length and a fitness_width")
    if fitness_width is not None and fitness_width <= 0:
        raise ValueError("The fitness_width must be positive")
    if not 0 <= recombination_rate <= 1:
        raise ValueError("The recombination_rate must be between 0 and 1")
    if recombination_rate > 0 and (min_chain_length is None or max_gap is None):
        raise ValueError("Recombination needs a min_chain_length and a max_gap")
    if min_chain_fraction is not None and not 0 < min_chain_fraction <= 1:
        raise ValueError("The min_chain_fraction must be greater than 0, and at most 1")
    if simplify_interval is not None and simplify_interval < 1:
        raise ValueError("The simplify_interval must be at least 1")
    if random_seed is None:
        random_seed = arguments["random_seed"] = int(np.random.default_rng().integers(1, 2**32))
    rng = np.random.default_rng(random_seed)
    tables = gigl.Tables()
    population = [tables.nodes.add_row(generations, metadata={})]  # the founder: no events
    lengths = [1]  # the length of each genome in the population
    for time in range(generations - 1, -1, -1):
        flags = gigl.NODE_IS_SAMPLE if time == 0 else 0
        children, child_lengths = [], []
        if target_length is not None:
            # The probability of each genome being a parent, in proportion to its fitness
            # (subtracting the largest log fitness first, so that exp() can't underflow to 0)
            log_fitness = -((np.array(lengths) - target_length) ** 2) / (2 * fitness_width**2)
            weights = np.exp(log_fitness - log_fitness.max())
            parent_probabilities = weights / weights.sum()
        else:
            log_fitness = parent_probabilities = None
        for _ in range(min(2 * len(population), population_size)):
            i = _choose_parent(rng, population, parent_probabilities)
            # The genome the child inherits, as segments [parent, parent_start, length]
            segments = [[population[i], 0, lengths[i]]]
            events = {}  # recorded in the child's metadata
            if recombination_rate > 0 and len(population) > 1 and rng.random() < recombination_rate:
                j = _choose_other_parent(rng, i, len(population), log_fitness)
                shortest = min_chain_length
                if min_chain_fraction is not None:
                    shortest = min(shortest, min_chain_fraction * min(lengths[i], lengths[j]))
                allowed = recombination.allowed_crossovers(
                    tables, population[i], population[j], min_chain_length=shortest, max_gap=max_gap
                )
                breaks = recombination.random_crossover(allowed, rng)
                if breaks is not None:
                    i_break, j_break = breaks
                    segments = [[population[i], 0, i_break], [population[j], j_break, lengths[j] - j_break]]
                    events["crossover"] = [int(i_break), int(j_break)]
            pieces, child_length = _duplication_or_deletion(
                rng, segments, duplication_rate, deletion_rate, mean_length, events
            )
            child = tables.nodes.add_row(time, flags=flags, metadata=events)
            _add_iedges(tables, child, segments, pieces)
            children.append(child)
            child_lengths.append(child_length)
        population, lengths = children, child_lengths
        if recombination_rate > 0 or simplify_interval is not None:
            tables.validate()  # so that the next generation can trace through this one
        if simplify_interval is not None and (generations - time) % simplify_interval == 0:
            node_map = tables.simplify(population, record_provenance=False)
            population = [int(node_map[u]) for u in population]
    if simplify_interval is not None:
        tables.simplify(population, record_provenance=False)
    tables.sort()
    tables.provenances.add_row(provenance.make_record({"command": "sim_single_origin", **arguments}))
    return tables.graph()


def _choose_parent(rng, population, parent_probabilities):
    """
    The index of a parent in the population: in proportion to the probabilities if given,
    otherwise uniformly
    """
    if parent_probabilities is None:
        return rng.integers(len(population))
    return rng.choice(len(population), p=parent_probabilities)


def _choose_other_parent(rng, i, num_genomes, log_fitness):
    """
    The index of a second parent, other than ``i``: in proportion to the fitness of the
    other genomes if ``log_fitness`` is given, otherwise uniformly. (Choosing from all the
    genomes until one other than ``i`` comes up could go on for ever, if the others' weights
    are all 0: so the weights are computed from the others only, relative to the fittest of
    them, which has weight 1.)
    """
    others = np.delete(np.arange(num_genomes), i)
    if log_fitness is None:
        return int(others[rng.integers(len(others))])
    weights = np.exp(log_fitness[others] - log_fitness[others].max())
    return int(others[rng.choice(len(others), p=weights / weights.sum())])


def _stretch_length(rng, mean_length, max_length):
    """
    The length of a duplicated or deleted stretch: geometric with mean ``mean_length``,
    conditioned on being at most ``max_length`` (by redrawing). As a length of 1 has
    probability ``1 / mean_length``, this takes at most ``mean_length`` draws on average.
    """
    while True:
        length = rng.geometric(1 / mean_length)
        if length <= max_length:
            return int(length)


def _duplication_or_deletion(rng, segments, duplication_rate, deletion_rate, mean_length, events):
    """
    Choose whether a child, inheriting the genome made of ``segments`` (a list of
    ``[parent, parent_start, length]``), has a duplication or deletion, and record it in
    ``events``. Return the child's genome as pieces, each a (child_left, child_right,
    inherited_left) tuple (in the coordinates of the inherited genome), and its length.
    """
    n = sum(length for _, _, length in segments)
    event = rng.random()
    if event < duplication_rate:
        # Repeat positions [s, s + L) of the parent: the copy follows the original
        L = _stretch_length(rng, mean_length, n)
        s = int(rng.integers(0, n - L + 1))
        events["duplication"] = [s, L]
        return [(0, s + L, 0), (s + L, s + 2 * L, s), (s + 2 * L, n + L, s + L)], int(n + L)
    if event < duplication_rate + deletion_rate and n > 1:
        # Remove positions [s, s + L) of the parent
        L = _stretch_length(rng, mean_length, n - 1)
        s = int(rng.integers(0, n - L + 1))
        events["deletion"] = [s, L]
        return [(0, s, 0), (s, n - L, s + L)], int(n - L)
    return [(0, n, 0)], int(n)


def _add_iedges(tables, child, segments, pieces):
    """
    Add the iedges from the parents to a child, whose genome is made of ``pieces`` (as
    returned by :func:`_duplication_or_deletion`) of the genome made of ``segments``
    """
    for child_left, child_right, inherited_left in pieces:
        # Cut the piece where it crosses from one segment (and parent) to the next
        segment_start = 0
        for parent, parent_start, length in segments:
            left = max(inherited_left, segment_start)
            right = min(inherited_left + child_right - child_left, segment_start + length)
            if left < right:
                tables.iedges.add_row(
                    child,
                    parent,
                    child_left=int(child_left + left - inherited_left),
                    child_right=int(child_left + right - inherited_left),
                    parent_left=int(parent_start + left - segment_start),
                    parent_right=int(parent_start + right - segment_start),
                )
            segment_start += length
