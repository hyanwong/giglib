"""
A base class for forward-time simulators that place one crossover per meiosis in chains of
homology between the two parental genomes, with rates from any map nodes, and helpers for
building a child's genome as a list of *segments* of its parents' genomes.

A segment is a list ``[parent, parent_start, length, reversed, chromosome]``: the child's
next ``length`` positions are the parent's positions from ``parent_start`` on ``chromosome``,
in order, or in the reverse order if ``reversed`` is True (an inverted copy, whose first
position is the parent's ``parent_start + length - 1``). A child's segments are all of one of
its chromosomes, but can come from different chromosomes of its parents (e.g. a transposable
element that moves between chromosomes).
"""

import numpy as np

import giglib as gigl
from giglib.tools import recombination

from .one_break_inversions import DTWF_one_break_no_rec_inversions_slow_sim


class DTWF_crossover_sim(DTWF_one_break_no_rec_inversions_slow_sim):
    """
    A DTWF simulator with one crossover per chromosome per meiosis, placed only in *chains*
    of homology between the two parental copies of the chromosome that span at least ``min_chain_length``
    positions (of the parent the break is proposed in), whose blocks are separated by gaps
    of at most ``max_gap`` positions (see :ref:`sec_design_homology`). If the GIG has map
    nodes (see :class:`~giglib.tools.recombination.RecombinationRates`), crossovers are
    placed in proportion to the rates of their maps, with a rate of 1 elsewhere. If there is
    no place for a crossover (e.g. if one genome's insertions are closer together than
    ``min_chain_length``), the meiosis has none, and the child inherits one of the two
    genomes whole, chosen at random, unless ``require_crossover`` is True. A genome can have
    several chromosomes (given as ``seq_lens`` to ``run()``): each is inherited
    independently, with its own crossover, and from either of the parent's two genomes on
    each side of it, chosen at random, so the chromosomes assort independently.

    On its own, it simulates crossovers with no mutations. It is mainly a base class: a
    subclass plans each child (see :meth:`plan_inheritance`), e.g. from the segments given
    by :meth:`crossover_segments`, changed by its own mutations, and turned into iedges by
    :func:`segment_iedges`.

    :param int min_chain_length: The shortest chain of homology in which a crossover can
        be placed
    :param int max_gap: The largest gap between consecutive blocks of a chain
    :param bool sample_crossovers: If True (default), place each crossover by proposing
        breaks and checking the homology near each
        (:func:`~giglib.tools.recombination.sample_crossover`). If False, find all the
        homology between the parents and choose from every allowed crossover
        (:func:`~giglib.tools.recombination.allowed_crossovers`): exact, and a reference for
        sampling, but much slower as the ancestry grows
    :param bool require_crossover: If True, raise an error if there is no place for a
        crossover, rather than passing on one genome whole (default False)
    :param int simplify_interval: If given, simplify the tables every this many
        generations, with a horizon at the founders, so that their ancestry isn't traced
        again each time (see
        :class:`~giglib.tools.simulation.dtwf.DTWF_simulator`), and fully at the end
    :param int full_simplify_interval: If given, simplify the tables fully every this
        many generations (and at the end)
    """

    # A chain of homology is measured in the first of the parent's genomes (see
    # find_crossover), so the parent's genomes are given in a random order, so that neither
    # is favoured
    random_genome_order = True

    def __init__(
        self,
        *,
        min_chain_length,
        max_gap,
        sample_crossovers=True,
        require_crossover=False,
        skip_validate=False,
        initial_sizes=None,
        simplify_interval=None,
        full_simplify_interval=None,
    ):
        super().__init__(
            skip_validate=skip_validate,
            initial_sizes=initial_sizes,
            simplify_interval=simplify_interval,
            full_simplify_interval=full_simplify_interval,
        )
        self.min_chain_length = min_chain_length
        self.max_gap = max_gap
        self.sample_crossovers = sample_crossovers
        self.require_crossover = require_crossover
        self._rates = None  # (tables, their RecombinationRates, or None if no map nodes)

    @staticmethod
    def _sample_founders(gig):
        """
        The founders when continuing a GIG, unless others are given: its sample nodes at
        time 0 (e.g. the last generation of an earlier simulation)
        """
        nodes = gig.tables.nodes
        return np.flatnonzero((nodes.time == 0) & (nodes.flags & gigl.NODE_IS_SAMPLE > 0)).tolist()

    def _start_from_graph(self, gig, founders, random_seed, chromosomes=None):
        """
        Start continuing a GIG from the genomes ``founders``, which must be in pairs that
        are the two genomes of an individual, at time 0, with no chromosomes other than
        ``chromosomes`` (by default, any, but the same for every founder, as each meiosis
        plans every chromosome of the parents):
        take the GIG's tables, make the population of founders, and seed the random number
        generator. A subclass then sets up anything it keeps about the founders (e.g. its
        cache), and calls ``_continue()``. Return the random seed, for the provenance record.
        """
        if len(founders) == 0:
            raise ValueError("There must be at least one founder")
        # The children are added below the founders, one generation at a time
        if any(gig.tables.nodes.time[u] != 0 for u in founders):
            raise ValueError("The founders must be at time 0")
        if chromosomes is None:
            if len({gig.tables.iedges.chromosomes_as_child(u) for u in founders}) > 1:
                raise ValueError("The founders must all have the same chromosomes")
        elif any(set(gig.tables.iedges.chromosomes_as_child(u)) - set(chromosomes) for u in founders):
            raise ValueError(f"The founders must have no chromosomes other than {list(chromosomes)}")
        genomes = {}  # each founder's nodes
        for u in founders:
            genomes.setdefault(int(gig.tables.nodes.individual[u]), []).append(u)
        if gigl.NULL in genomes or any(len(nodes) != 2 for nodes in genomes.values()):
            raise ValueError("The founders must be in pairs that are the two genomes of an individual (a diploid)")
        # Simplification keeps the nodes where lineages end, but may bypass other nodes, so
        # maps are only supported on roots (nodes with no parent), as the simulators make
        tables = gig.tables
        for u in np.flatnonzero(tables.nodes.flags & gigl.NODE_HAS_RECOMBINATION_RATE).tolist():
            metadata = tables.nodes[u].metadata
            has_map = isinstance(metadata, dict) and "recombination_rate" in metadata
            if has_map and len(tables.iedges.ids_for_child(u)) > 0:
                raise ValueError(
                    f"Map node {u} has a recombination map but also a parent: maps are only supported on roots, "
                    "as simplification can remove other nodes"
                )
        self.tables = gig.dump_tables()
        self.tables.time_units = "generations"
        self.default_homology_root = None  # the founders' ancestry is in the GIG
        self.pop = {individual: tuple(nodes) for individual, nodes in genomes.items()}
        self.horizon, self._generations_done = 0, 0  # (the founders are at time 0)
        self._rates = None
        return self._seed(random_seed)

    def initialise_population(self, time, size, seq_lens, node_flags=None):
        pop = super().initialise_population(time, size, seq_lens, node_flags)
        self._rates = None
        return pop

    def _recombination_rates(self):
        """
        The rates of the breaks of the genomes, from the maps of their map nodes, or None
        for uniform rates if the GIG has no map nodes. A subclass that makes map nodes
        after the tables are set up must set ``self._rates`` to None.
        """
        # (Kept for these tables: a map node stays one, and new nodes aren't map nodes)
        if self._rates is None or self._rates[0] is not self.tables:
            rates = None
            if np.any(self.tables.nodes.flags & gigl.NODE_HAS_RECOMBINATION_RATE):
                rates = recombination.RecombinationRates(self.tables, default_rate=1)
            self._rates = (self.tables, rates)
        return self._rates[1]

    def prepare_generation(self):
        # Read the maps of any new map nodes now, rather than while planning
        rates = self._recombination_rates()
        if rates is not None:
            rates._update()

    def find_crossover(self, focal_parent, other_parent, rng, chromosome=0):
        """
        Choose where to break ``chromosome`` of ``focal_parent`` and of ``other_parent`` (two
        genomes) for a crossover, and return the two breaks (each between two positions), or None if there
        is no place for one, using the rules
        of :func:`~giglib.tools.recombination.allowed_crossovers`: in a long enough chain of
        homology, and in the same orientation in both.
        One is chosen by proposing breaks of ``focal_parent`` uniformly until one is allowed
        (:func:`~giglib.tools.recombination.sample_crossover`), or, without
        ``sample_crossovers``, uniformly from all the allowed breaks; with map nodes,
        either way, in proportion to the rates of the breaks of ``focal_parent``. The rules
        aren't symmetrical (a chain's length is the stretch of ``focal_parent`` it spans),
        so swapping the two can change which crossovers are allowed: the caller chooses
        which is focal (in a simulation, the first of the parent's genomes, which are given
        in a random order). Random numbers are drawn from ``rng``.
        """
        if self.sample_crossovers:
            breaks = recombination.sample_crossover(
                self.tables,
                focal_parent,
                other_parent,
                rng,
                # (an empty genome, e.g. one whose copies were all excised, has no iedges)
                u_length=self.tables.iedges.max_pos_as_child(focal_parent, chromosome=chromosome) or 0,
                v_length=self.tables.iedges.max_pos_as_child(other_parent, chromosome=chromosome) or 0,
                min_chain_length=self.min_chain_length,
                max_gap=self.max_gap,
                rates=self._recombination_rates(),
                chromosome=chromosome,
            )
        else:
            allowed = recombination.allowed_crossovers(
                self.tables,
                focal_parent,
                other_parent,
                min_chain_length=self.min_chain_length,
                max_gap=self.max_gap,
                rates=self._recombination_rates(),
                chromosome=chromosome,
            )
            breaks = recombination.random_crossover(
                allowed, rng, rates=self._recombination_rates(), u=focal_parent, chromosome=chromosome
            )
        return breaks

    def crossover_segments(self, parent_nodes, rng, chromosome=0):
        """
        Make ``chromosome`` of a child genome from a crossover between that chromosome of
        the two parental genomes in ``parent_nodes``, and return ``(left_parent, left_break, right_parent, right_break,
        segments)``: the parent that gives the left of the child (up to ``left_break``) and
        the one that gives the right (from ``right_break``), chosen at random, and the child's
        chromosome as a list of segments in order (see :mod:`~giglib.tools.simulation.crossovers`).
        If there is no place for a crossover, the left parent gives the whole child, so its
        break is at its end, as is the right parent's (unless ``require_crossover`` is True,
        when an error is raised)
        """
        # The first parental genome is the focal one for the crossover (see find_crossover):
        # new_population gives the parent's genomes in a random order (random_genome_order)
        focal_parent, other_parent = parent_nodes
        found = self.find_crossover(focal_parent, other_parent, rng, chromosome)
        if found is None and self.require_crossover:
            raise ValueError(f"No place for a crossover between {focal_parent} and {other_parent}")
        # Choose at random which parent gives the left of the child's genome
        left_parent, right_parent = (focal_parent, other_parent) if rng.random() < 0.5 else (other_parent, focal_parent)
        # (an empty genome, e.g. one whose copies were all excised, has no iedges)
        right_length = self.tables.iedges.max_pos_as_child(right_parent, chromosome=chromosome) or 0
        if found is None:  # no crossover: the left parent gives the whole chromosome
            left_break = self.tables.iedges.max_pos_as_child(left_parent, chromosome=chromosome) or 0
            right_break = right_length
        else:
            breaks = dict(zip((focal_parent, other_parent), found))
            left_break, right_break = breaks[left_parent], breaks[right_parent]
        segments = [
            segment
            for segment in (
                [left_parent, 0, left_break, False, chromosome],
                [right_parent, right_break, right_length - right_break, False, chromosome],
            )
            if segment[2] > 0
        ]
        return left_parent, left_break, right_parent, right_break, segments

    def chromosomes(self, parent_nodes):
        """
        The chromosomes of the two parental genomes in ``parent_nodes``, in order, which
        must be the same for both
        """
        u, v = parent_nodes
        chromosomes = self.tables.iedges.chromosomes_as_child(u)
        if chromosomes != self.tables.iedges.chromosomes_as_child(v):
            raise ValueError(f"Genomes {u} and {v} must have the same chromosomes")
        return chromosomes

    def plan_inheritance(self, parent_nodes, _, rng):
        """
        Plan a child genome from a crossover on each chromosome between the two parent
        genomes, as a list of iedges (see
        :meth:`~giglib.tools.simulation.dtwf.DTWF_simulator.plan_inheritance`)
        """
        iedges = []
        for chromosome in self.chromosomes(parent_nodes):
            *_, segments = self.crossover_segments(parent_nodes, rng, chromosome)
            iedges += segment_iedges(segments, chromosome)
        return iedges


def segment_iedges(segments, chromosome=0):
    """
    The iedges of a chromosome of a child genome made of ``segments`` (in order), as a list
    of keyword arguments for :meth:`~giglib.tables.IEdgeTable.add_row` (other than the
    child), merging consecutive segments that continue each other in the same parent
    """
    iedges = []
    child_left = 0
    for parent, parent_start, length, is_reversed, parent_chromosome in merge_segments(segments):
        parent_left, parent_right = parent_start, parent_start + length
        if is_reversed:
            parent_left, parent_right = parent_right, parent_left
        iedges.append(
            {
                "parent": parent,
                "child_left": child_left,
                "child_right": child_left + length,
                "parent_left": parent_left,
                "parent_right": parent_right,
                "child_chromosome": chromosome,
                "parent_chromosome": parent_chromosome,
            }
        )
        child_left += length
    return iedges


def segment_source(segments, x):
    """
    The ``(parent, parent position, parent chromosome)`` of position ``x`` of a genome made
    of ``segments``
    """
    start = 0
    for parent, parent_start, length, is_reversed, chromosome in segments:
        if x < start + length:
            offset = x - start
            return parent, parent_start + (length - 1 - offset if is_reversed else offset), chromosome
        start += length
    raise ValueError(f"Position {x} is beyond the end of the genome")


def split_segments(segments, x):
    """
    Split the segments (in place) so that one starts at position ``x``, and return its
    index (``len(segments)`` if ``x`` is the end of the genome)
    """
    start = 0
    for i, (parent, parent_start, length, is_reversed, chromosome) in enumerate(segments):
        if x == start:
            return i
        if x < start + length:
            left, right = x - start, start + length - x  # the lengths of the two pieces
            if is_reversed:  # the left piece is the end of the parent's interval
                pieces = [
                    [parent, parent_start + right, left, True, chromosome],
                    [parent, parent_start, right, True, chromosome],
                ]
            else:
                pieces = [
                    [parent, parent_start, left, False, chromosome],
                    [parent, parent_start + left, right, False, chromosome],
                ]
            segments[i : i + 1] = pieces
            return i + 1
        start += length
    if x == start:
        return len(segments)
    raise ValueError(f"Position {x} is beyond the end of the genome")


def copy_segments(segments, left, right, *, reverse=False):
    """
    New segments for a copy of positions ``left`` to ``right`` of a genome made of
    ``segments`` (which are split there, in place), reversed if ``reverse`` is True
    """
    i = split_segments(segments, left)
    j = split_segments(segments, right)
    copied = [list(segment) for segment in segments[i:j]]
    if reverse:
        copied = [
            [parent, parent_start, length, not is_reversed, chromosome]
            for parent, parent_start, length, is_reversed, chromosome in copied
        ]
        copied.reverse()
    return copied


def merge_segments(segments):
    """
    Merge consecutive segments that continue each other in the same chromosome of the same
    parent, in the same orientation
    """
    merged = []
    for parent, parent_start, length, is_reversed, chromosome in segments:
        if merged:
            last = merged[-1]
            if last[0] == parent and last[3] == is_reversed and last[4] == chromosome:
                if not is_reversed and last[1] + last[2] == parent_start:
                    last[2] += length
                    continue
                if is_reversed and parent_start + length == last[1]:
                    last[1], last[2] = parent_start, last[2] + length
                    continue
        merged.append([parent, parent_start, length, is_reversed, chromosome])
    return merged
