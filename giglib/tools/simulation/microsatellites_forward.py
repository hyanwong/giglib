"""
A forward-time simulator with microsatellites (and optionally a centromere), which places
crossovers using chains of homology (see :mod:`giglib.tools.homology`).
"""

import collections.abc

import numpy as np

import giglib as gigl
from giglib.tools import indels, recombination

from .one_break_inversions import DTWF_one_break_no_rec_inversions_slow_sim


class DTWF_microsatellite_sim(DTWF_one_break_no_rec_inversions_slow_sim):
    """
    A simple simulator, mainly intended as a test harness for the homology algorithms in
    :mod:`giglib.tools.homology` (it generates genomes with many small differences in
    length, and many small tandem copies), rather than as a realistic model.

    A DTWF simulator with one crossover per chromosome per meiosis, and microsatellites:
    loci of tandem repeat units whose number changes by one with probability
    ``mutation_rate`` per locus per meiosis (see :issue:`202`). An expansion copies the
    last repeat unit of the locus from the parent (so the copy's homology is recorded,
    as for slippage), and a contraction deletes the last repeat unit.

    Crossovers are only placed in *chains* of homology between the two parental genomes
    that span at least ``min_chain_length`` positions (of the parent the break is proposed
    in), whose blocks are separated by gaps of at most ``max_gap`` positions (see
    :ref:`sec_design_homology`), and never inside a
    microsatellite. So crossovers are allelic, however many repeat units the parents
    carry. The simulator records where the microsatellites are in each genome (in
    :attr:`loci`), as it is what creates them.

    A *centromere* can also be given: a long array of repeat units, which (like the
    microsatellites) is excluded from crossovers, but changes by several units at a time,
    as a stand-in for the unequal exchange and gene conversion by which real centromeric
    arrays evolve. With probability ``centromere_rate`` per meiosis, a run of ``k``
    consecutive units, starting at a random unit, is either copied (a tandem duplication,
    inserted after the run) or deleted (never all of the array), with equal probability,
    where ``k`` is drawn from a geometric distribution with mean ``centromere_mean_units``
    (and drawn again if it is too long). In the founders, every unit of the centromere is a
    copy of the same unit of their common ancestor (the grand MRCA, at time +inf, which is
    kept in the output), so all the units are homologous. The centromere is recorded with the
    microsatellites in :attr:`loci`. Tracking it in each genome is the
    same as defining it on the founders and inheriting it through homology (see
    :ref:`sec_design_annotations`).

    :param list loci: The microsatellites, as a list of ``(position, unit_length,
        num_units)`` tuples in the coordinates of the founding genomes (on chromosome 0),
        which must not overlap
    :param float mutation_rate: The probability that a locus gains or loses a repeat unit
        in each meiosis (with equal probability, but never losing its last unit)
    :param int min_chain_length: The shortest chain of homology in which a crossover can
        be placed
    :param int max_gap: The largest gap between consecutive blocks of a chain
    :param tuple centromere: The centromere, as a ``(position, unit_length, num_units)``
        tuple in the coordinates of the founding genomes, which must not overlap the
        microsatellites (default: None, for no centromere)
    :param float centromere_rate: The probability that the centromere changes in each
        meiosis (default: 0)
    :param float centromere_mean_units: The mean number of units copied or deleted when
        the centromere changes (default: 1)
    :param bool sample_crossovers: If True, place each crossover by proposing breaks and
        checking the homology near each
        (:func:`~giglib.tools.recombination.sample_crossover`), rather than by finding all
        the homology between the parents and choosing from every allowed crossover
        (:func:`~giglib.tools.recombination.allowed_crossovers`), which is the default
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
        loci,
        *,
        mutation_rate,
        min_chain_length,
        max_gap,
        centromere=None,
        centromere_rate=0,
        centromere_mean_units=1,
        sample_crossovers=False,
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
        if centromere_mean_units < 1:
            raise ValueError("centromere_mean_units must be at least 1")
        # The microsatellites in order, then the centromere (if any), so that the
        # centromere is the last locus
        self._founder_loci = sorted(loci)
        if centromere is not None:
            if centromere[1] < 1 or centromere[2] < 1:
                raise ValueError("A centromere must have at least one unit, of at least one position")
            self._founder_loci.append(tuple(centromere))
        self.has_centromere = centromere is not None
        in_order = sorted(self._founder_loci)
        if in_order and in_order[0][0] < 0:
            raise ValueError("Microsatellite loci must be within the sequence")
        for (position, unit, num), next_locus in zip(in_order, in_order[1:]):
            if position + unit * num > next_locus[0]:
                raise ValueError("Microsatellite loci must not overlap")
        self.mutation_rate = mutation_rate
        self.centromere_rate = centromere_rate
        self.centromere_mean_units = centromere_mean_units
        self.min_chain_length = min_chain_length
        self.max_gap = max_gap
        self.sample_crossovers = sample_crossovers
        self._set_loci_order(self._founder_loci)
        # For each node, its loci as arrays in order: the offset of each from its reference
        # start (self._reference, shared by all genomes), and its number of units (see Loci)
        self._reference = np.zeros(0, dtype=np.int64)
        self._loci = {}
        self._loci_snapshot = None  # the Loci returned by loci, until _loci changes

    def initialise_population(self, time, size, seq_lens, node_flags=None):
        if set(seq_lens) != {0}:
            raise ValueError("This simulator only supports a single chromosome (0)")
        if any(position + unit * num > seq_lens[0] for position, unit, num in self._founder_loci):
            raise ValueError("Microsatellite loci must be within the sequence")
        pop = super().initialise_population(time, size, seq_lens, node_flags)
        self._set_loci_order(self._founder_loci)
        in_order = sorted(self._founder_loci)
        self._reference = np.array([start for start, _, _ in in_order], dtype=np.int64)
        offsets = np.zeros(len(in_order), dtype=np.int32)
        nums = np.array([num for _, _, num in in_order], dtype=np.int32)
        self._loci = {u: (offsets, nums) for nodes in pop.values() for u in nodes}
        self._loci_snapshot = None
        return pop

    def _remap_nodes(self, node_map, current):
        super()._remap_nodes(node_map, current)
        # Only the current population's loci are needed for the next generation
        self._loci = {int(node_map[u]): self._loci[u] for u in current}
        self._loci_snapshot = None

    def _set_loci_order(self, founder_loci):
        # Every genome has the same loci, in the same order along it (crossovers are allelic),
        # with the same unit lengths: so the unit lengths, and which locus is the centromere
        # (the last of founder_loci, if any), are kept once, for all genomes
        in_order = sorted(founder_loci)
        self._units = np.array([unit for _, unit, _ in in_order], dtype=np.int64)
        self._centromere_index = in_order.index(founder_loci[-1]) if self.has_centromere else None

    @property
    def loci(self):
        """
        The microsatellites (and centromere, if any) of each genome of the simulation, as
        :class:`Loci`: e.g. ``sim.loci[u]`` is a list of ``(start, unit_length, num_units)``
        tuples, in order along genome ``u``. Every genome has the same loci, in the same
        order (as crossovers are allelic), so the ``i``-th locus of each genome is the same
        locus, and :attr:`Loci.centromere` says which, if any, is the centromere. To
        continue a simulation with :meth:`run_from_graph`, give it the loci of the last
        generation (the founders must be at time 0), e.g.
        ``sim.loci.subset(gig.sample_nodes(time=0).ids)``.

        It is a snapshot, which doesn't change as the simulation continues, and is made
        once each time the loci change, so reading it repeatedly is cheap.

        :rtype: Loci
        """
        if self._loci_snapshot is None:
            self._loci_snapshot = Loci._from_offsets(
                self._units, self._reference, self._loci, centromere=self._centromere_index
            )
        return self._loci_snapshot

    def run_from_tree_sequence(self, ts, microsatellites, gens, *, num_diploids=None, random_seed=None):
        """
        Continue a population given as a tree sequence forward in time, for ``gens``
        generations, rather than starting from identical founders (as ``run()`` does). For
        example, the tree sequence can come from msprime, with microsatellites from one of
        its microsatellite mutation models (e.g. from
        :func:`~giglib.tools.simulation.microsatellites_backward.microsatellites_tree_sequence`),
        and also other indels (as alleles with gaps), to start with realistic variation and
        the ancestry it implies. It is converted with
        :func:`giglib.tools.indels.from_tree_sequence`, each founder's microsatellites are
        worked out from it, and it is then continued with :meth:`run_from_graph`. Only
        microsatellites with a site (with its number of repeats) are tracked, so can mutate:
        one with no site doesn't vary in the founders, and is left as ordinary sequence. The
        tree sequence's individuals, each with two sample nodes (as msprime makes for
        diploids), are the founders, and their ancestry (and mutations) are kept, so homology
        between the founders is found through it. The microsatellite loci given to the
        constructor are ignored.

        A centromere given to the constructor, as ``(position, unit_length, num_units)``,
        is at ``position`` of the tree sequence, which must be an integer position with no
        site: there, every founder has the same array of ``num_units`` units (so the
        centromere is a single position of the tree sequence, across which msprime has, in
        effect, no recombination). It is converted like a microsatellite: its units are all
        copies of one unit of its own repeat ancestor, so are homologous to each other, and
        the founders' arrays then change as they do from identical founders.

        :param tskit.TreeSequence ts: The population to start from
        :param dict microsatellites: For each position of a site of ``ts`` that is a
            microsatellite, its motif or the length of its repeat unit (as for
            :func:`giglib.tools.indels.from_tree_sequence`)
        :param int gens: The number of generations to simulate
        :param int num_diploids: The number of diploids in each generation (default: the
            number of founders)
        :param int random_seed: The random seed
        :return: A GIG, of the founders' ancestry and the simulated generations
        :rtype: giglib.Graph
        """
        centromere = None
        if self.has_centromere:
            ts, microsatellites, centromere = self._with_centromere(ts, microsatellites)
        gig, (samples, unit_lengths, reference, offsets, num_units) = (
            indels._from_tree_sequence_with_microsatellite_loci(ts, microsatellites)
        )
        loci = Loci._from_offsets(
            unit_lengths,
            reference,
            {u: (offsets[i], num_units[i]) for i, u in enumerate(samples)},
            centromere=centromere,
        )
        return self.run_from_graph(gig, loci, gens, num_diploids=num_diploids, random_seed=random_seed)

    def _with_centromere(self, ts, microsatellites):
        """
        The tree sequence with the centromere given to the constructor as a site with
        ``num_units`` repeats (and no mutations) at its position, the microsatellites
        including it, and the index of the centromere among the loci of the result
        """
        position, unit, num = self._founder_loci[-1]
        if int(position) != position or not 0 <= position < ts.sequence_length:
            raise ValueError("The centromere's position must be an integer position of the tree sequence")
        if position in microsatellites or np.any(ts.tables.sites.position == position):
            raise ValueError("The centromere's position must not have a site, or be a microsatellite")
        tables = ts.dump_tables()
        tables.sites.add_row(position=position, ancestral_state=str(num))
        tables.sort()
        ts = tables.tree_sequence()
        microsatellites = {**microsatellites, position: unit}
        # The loci are those microsatellites with a site (see indels.from_tree_sequence), in
        # order: the centromere's index is the number of them before it
        with_sites = set(ts.tables.sites.position.tolist())
        centromere = sum(1 for p in microsatellites if p in with_sites and p < position)
        return ts, microsatellites, centromere

    def run_from_graph(self, gig, loci, gens, *, num_diploids=None, random_seed=None):
        """
        Continue a population given as a GIG forward in time, for ``gens`` generations, for
        example the output of an earlier simulation, or a tree sequence converted once and
        continued several times. The founders are the nodes in ``loci``, which must be in
        pairs that are the two genomes of an individual (a diploid), at time 0, each with a
        single chromosome (0), and their ancestry (and
        mutations) are kept, so homology between them is found through it. A GIG doesn't
        record where the microsatellites are, so they are given in ``loci`` (e.g.
        ``sim.loci.subset(founders)``, from :attr:`loci` of an earlier simulation),
        including which is the centromere, if any. The microsatellite loci and centromere
        given to the constructor are ignored (though ``centromere_rate`` and
        ``centromere_mean_units`` are used).

        :param giglib.Graph gig: The population to start from
        :param Loci loci: The microsatellites of each founder, in its coordinates
        :param int gens: The number of generations to simulate
        :param int num_diploids: The number of diploids in each generation (default: the
            number of founders)
        :param int random_seed: The random seed
        :return: A GIG, of the founders' ancestry and the simulated generations
        :rtype: giglib.Graph
        """
        if not isinstance(loci, Loci):
            raise TypeError("loci must be a Loci, e.g. sim.loci.subset(founders) from an earlier simulation")
        founders = sorted(loci)
        if len(founders) == 0:
            raise ValueError("There must be at least one founder (in loci)")
        # The simulation never loses the last unit of a microsatellite, and expands one by
        # copying its last unit, so each must have one (e.g. not missing data in a founder)
        if any(np.any(loci.arrays(u)[1] < 1) for u in founders):
            raise ValueError("Each microsatellite of each founder must have at least one unit")
        # The children are added below the founders, one generation at a time
        if any(gig.tables.nodes.time[u] != 0 for u in founders):
            raise ValueError("The founders must be at time 0")
        if any(set(gig.tables.iedges.chromosomes_as_child(u)) - {0} for u in founders):
            raise ValueError("This simulator only supports a single chromosome (0)")
        self.tables = gig.dump_tables()
        self.tables.time_units = "generations"
        self.rng = np.random.default_rng(random_seed)
        self.grand_mrca = None  # the founders' ancestry is in the GIG
        genomes = {}  # each founder's nodes
        for u in founders:
            genomes.setdefault(int(self.tables.nodes.individual[u]), []).append(u)
        if gigl.NULL in genomes or any(len(nodes) != 2 for nodes in genomes.values()):
            raise ValueError("The founders must be in pairs that are the two genomes of an individual (a diploid)")
        self.pop = {individual: tuple(nodes) for individual, nodes in genomes.items()}
        self.horizon, self._generations_done = 0, 0  # (the founders are at time 0)
        # (The loci given to the constructor are kept, for starting from a tree sequence or
        # from identical founders later: these founders' loci only replace them while running)
        self._units = loci.unit_lengths
        self._centromere_index = loci.centromere
        self._reference = loci._reference
        self._loci = {u: loci._genomes[u] for u in founders}
        self._loci_snapshot = None
        if num_diploids is None:
            num_diploids = len(self.pop)
        return self.run_more(num_diploids, gens)

    def add_founder_iedges(self, u, chromosome, length):
        """
        As for the base class, but each unit of the centromere (if any) inherits the same
        unit of the grand MRCA, so that the founders' centromeres are arrays of copies of a
        single unit, all homologous to each other
        """
        if not self.has_centromere:
            super().add_founder_iedges(u, chromosome, length)
            return
        start, unit, num = self._founder_loci[-1]
        end = start + unit * num
        pieces = [(0, start, 0)]  # (child_left, child_right, parent_left)
        pieces += [(start + k * unit, start + (k + 1) * unit, start) for k in range(num)]
        pieces.append((end, length, end))
        for child_left, child_right, parent_left in pieces:
            if child_right > child_left:
                self.add_iedge_row(
                    u,
                    self.grand_mrca,
                    child_left=child_left,
                    child_right=child_right,
                    parent_left=parent_left,
                    parent_right=parent_left + child_right - child_left,
                    child_chromosome=chromosome,
                    parent_chromosome=chromosome,
                )

    def find_crossover(self, focal_parent, other_parent):
        """
        Choose where to break ``focal_parent`` and ``other_parent`` (two genomes) for a
        crossover, and return the two breaks (each between two positions), using the rules
        of :func:`~giglib.tools.recombination.allowed_crossovers`: in a long enough chain of
        homology, in the same orientation in both, and not in a microsatellite of either.
        One is chosen uniformly from all the allowed breaks, or, with ``sample_crossovers``,
        by proposing breaks of ``focal_parent`` uniformly until one is allowed
        (:func:`~giglib.tools.recombination.sample_crossover`). The rules aren't symmetrical
        (a chain's length is the stretch of ``focal_parent`` it spans), so swapping the two
        can change which crossovers are allowed: the caller chooses which is focal (in a
        simulation, the first of the parent's genomes, which are given in a random order).
        """
        if self.sample_crossovers:
            breaks = recombination.sample_crossover(
                self.tables,
                focal_parent,
                other_parent,
                self.rng,
                u_length=self.tables.iedges.max_pos_as_child(focal_parent, chromosome=0),
                v_length=self.tables.iedges.max_pos_as_child(other_parent, chromosome=0),
                min_chain_length=self.min_chain_length,
                max_gap=self.max_gap,
                u_excluded=self._loci_intervals(focal_parent),
                v_excluded=self._loci_intervals(other_parent),
            )
        else:
            allowed = recombination.allowed_crossovers(
                self.tables,
                focal_parent,
                other_parent,
                min_chain_length=self.min_chain_length,
                max_gap=self.max_gap,
                u_excluded=self._loci_intervals(focal_parent),
                v_excluded=self._loci_intervals(other_parent),
            )
            breaks = recombination.random_crossover(allowed, self.rng)
        if breaks is None:
            raise ValueError(f"No place for a crossover between {focal_parent} and {other_parent}")
        return breaks

    def _loci_intervals(self, u):
        # The loci are in order and don't overlap, so their intervals are already normalised
        # (as sample_crossover needs). They are given as a view of the arrays, rather than
        # as a list of tuples, which would be rebuilt for every crossover
        offsets, nums = self._loci[u]
        starts = self._reference + offsets
        return _Intervals(starts, starts + self._units * nums)

    def add_inheritance_paths(self, parent_nodes, child, _):
        # The first parental genome is the focal one for the crossover (see find_crossover):
        # new_population gives the parent's genomes in a random order (random_genome_order)
        focal_parent, other_parent = parent_nodes
        focal_break, other_break = self.find_crossover(focal_parent, other_parent)
        breaks = {focal_parent: focal_break, other_parent: other_break}
        # Choose at random which parent gives the left of the child's genome
        left_parent, right_parent = (
            (focal_parent, other_parent) if self.rng.random() < 0.5 else (other_parent, focal_parent)
        )
        left_break, right_break = breaks[left_parent], breaks[right_parent]
        right_length = self.tables.iedges.max_pos_as_child(right_parent, chromosome=0)
        # The child's genome, as a list of [parent, parent_start, length] segments in order
        segments = [
            segment
            for segment in ([left_parent, 0, left_break], [right_parent, right_break, right_length - right_break])
            if segment[2] > 0
        ]
        # The loci before the break come from the left parent, and those after it from the
        # right parent (shifted to the child's coordinates). Crossovers are allelic, so both
        # parents have the same number of loci before their breaks
        left_offsets, left_nums = self._loci[left_parent]
        right_offsets, right_nums = self._loci[right_parent]
        left_starts, right_starts = self._reference + left_offsets, self._reference + right_offsets
        k = int(np.searchsorted(left_starts, left_break))
        if k != int(np.searchsorted(right_starts, right_break)):
            raise AssertionError("A crossover was not allelic: each microsatellite must be inherited once")
        starts = np.concatenate((left_starts[:k], right_starts[k:] - right_break + left_break))
        nums = np.concatenate((left_nums[:k], right_nums[k:]))
        # Mutations: the number of microsatellites that change is drawn at once (rather than
        # testing each), and only those are visited, in order along the genome, with the
        # centromere (which changes with its own probability)
        num_loci = len(starts)
        microsatellites = num_loci - (self._centromere_index is not None)
        chosen = self.rng.choice(microsatellites, self.rng.binomial(microsatellites, self.mutation_rate), replace=False)
        if self._centromere_index is not None:
            chosen[chosen >= self._centromere_index] += 1  # skip over the centromere
            chosen = np.append(chosen, self._centromere_index)
        changes = np.zeros(num_loci, dtype=np.int64)  # the change in length at each locus
        shift = 0  # the change in length before the current locus
        for index in np.sort(chosen).tolist():
            start, unit, num = int(starts[index]) + shift, int(self._units[index]), int(nums[index])
            if index == self._centromere_index:
                num_change = self._mutate_centromere(segments, start, unit, num)
            else:
                num_change = self._mutate_microsatellite(segments, start, unit, num)
            nums[index] += num_change
            changes[index] = num_change * unit
            shift += num_change * unit
        # Each locus moves by the changes in length of the loci before it
        starts += np.cumsum(changes) - changes
        self._loci[child] = (indels._as_int32(starts - self._reference), nums)
        self._loci_snapshot = None
        child_left = 0
        for parent, parent_start, length in _merge_segments(segments):
            self.add_iedge_row(
                child,
                parent,
                child_left=child_left,
                child_right=child_left + length,
                parent_left=parent_start,
                parent_right=parent_start + length,
            )
            child_left += length

    def _mutate_microsatellite(self, segments, start, unit, num):
        """
        Gain or lose one repeat unit (with equal probability, but never the last), at the
        end of the microsatellite at ``start`` (in ``segments``), and return the change in
        its number of units. An expansion copies the last unit from the parent.
        """
        end = start + unit * num
        if self.rng.random() < 0.5:
            parent, parent_start = _segment_source(segments, end - unit)
            i = _split_segments(segments, end)
            segments.insert(i, [parent, parent_start, unit])
            return 1
        if num > 1:
            i = _split_segments(segments, end - unit)
            j = _split_segments(segments, end)
            del segments[i:j]
            return -1
        return 0

    def _mutate_centromere(self, segments, start, unit, num):
        """
        With probability ``centromere_rate``, copy or delete a run of units of the
        centromere at ``start`` (in ``segments``), and return the change in its number of
        units
        """
        if self.rng.random() >= self.centromere_rate:
            return 0
        if self.rng.random() < 0.5:  # a tandem duplication of units j to j + k - 1
            k = _geometric_at_most(self.rng, self.centromere_mean_units, num)
            j = int(self.rng.integers(num - k + 1))
            left, right = start + j * unit, start + (j + k) * unit
            i = _split_segments(segments, left)
            end = _split_segments(segments, right)
            segments[end:end] = [list(segment) for segment in segments[i:end]]
            return k
        if num == 1:  # the last unit is never deleted
            return 0
        k = _geometric_at_most(self.rng, self.centromere_mean_units, num - 1)
        j = int(self.rng.integers(num - k + 1))
        i = _split_segments(segments, start + j * unit)
        end = _split_segments(segments, start + (j + k) * unit)
        del segments[i:end]
        return -k


def _geometric_at_most(rng, mean, limit):
    """
    A number drawn from a geometric distribution (on 1, 2, ...) with the given mean, drawn
    again until it is at most ``limit`` (which must be at least 1)
    """
    while True:
        k = int(rng.geometric(1 / mean))
        if k <= limit:
            return k


def _segment_source(segments, x):
    """
    The (parent, parent position) of position ``x`` of a genome made of ``segments``
    """
    start = 0
    for parent, parent_start, length in segments:
        if x < start + length:
            return parent, parent_start + x - start
        start += length
    raise ValueError(f"Position {x} is beyond the end of the genome")


def _split_segments(segments, x):
    """
    Split the segments (in place) so that one starts at position ``x``, and return its
    index (``len(segments)`` if ``x`` is the end of the genome)
    """
    start = 0
    for i, (parent, parent_start, length) in enumerate(segments):
        if x == start:
            return i
        if x < start + length:
            segments[i : i + 1] = [
                [parent, parent_start, x - start],
                [parent, parent_start + x - start, start + length - x],
            ]
            return i + 1
        start += length
    if x == start:
        return len(segments)
    raise ValueError(f"Position {x} is beyond the end of the genome")


def _merge_segments(segments):
    """
    Merge consecutive segments that continue each other in the same parent
    """
    merged = []
    for parent, parent_start, length in segments:
        if merged and merged[-1][0] == parent and merged[-1][1] + merged[-1][2] == parent_start:
            merged[-1][2] += length
        else:
            merged.append([parent, parent_start, length])
    return merged


class _Intervals(collections.abc.Sequence):
    """
    A read-only set of intervals (as in :mod:`giglib.intervals`), as a view of arrays of
    their left and right ends, so that it can be searched (e.g. by bisection) without
    making a list of tuples
    """

    def __init__(self, lefts, rights):
        self._lefts, self._rights = lefts, rights

    def __len__(self):
        return len(self._lefts)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return list(zip(self._lefts[index].tolist(), self._rights[index].tolist()))
        return int(self._lefts[index]), int(self._rights[index])


class Loci(collections.abc.Mapping):
    """
    The microsatellites (and centromere, if any) of a set of genomes, e.g. of the current
    generation of a simulation (:attr:`DTWF_microsatellite_sim.loci`). As a read-only
    mapping, it gives the loci of each genome (a node ID) as a list of ``(start,
    unit_length, num_units)`` tuples, in order along the genome, and :meth:`arrays` gives
    them as arrays.

    Every genome has the same loci, in the same order along it, with the same unit lengths,
    so these are kept once, and so that large populations with many microsatellites take
    little memory, each genome's loci are kept as 32-bit integers: the offset of each from
    a reference start shared by all the genomes (which differ only by the indels between
    them, however long the genome), and the number of units.

    :param unit_lengths: The length of the repeat unit of each locus, in order along the
        genomes
    :param dict arrays: For each genome (a node ID), its loci as a pair of arrays: the start
        of each locus, and its number of units, in the same order as ``unit_lengths``
    :param int centromere: The index of the locus that is the centromere, if any (default:
        None, for no centromere)
    """

    def __init__(self, unit_lengths, arrays, *, centromere=None):
        unit_lengths = np.asarray(unit_lengths, dtype=np.int64)
        reference = np.zeros(len(unit_lengths), dtype=np.int64)
        if arrays:
            reference = np.asarray(next(iter(arrays.values()))[0], dtype=np.int64)
        genomes = {}
        for u, (starts, num_units) in arrays.items():
            starts = np.asarray(starts, dtype=np.int64)
            if len(starts) != len(unit_lengths) or len(num_units) != len(unit_lengths):
                raise ValueError(f"Genome {u} must have the same number of loci as the unit lengths given")
            genomes[u] = (indels._as_int32(starts - reference), indels._as_int32(num_units))
        self._set(unit_lengths, reference, genomes, centromere)

    @classmethod
    def _from_offsets(cls, unit_lengths, reference, genomes, *, centromere=None):
        """
        As the constructor, but given each genome's loci as their offsets from the
        ``reference`` starts (as 32-bit integers, which are used as they are)
        """
        loci = cls.__new__(cls)
        loci._set(unit_lengths, reference, genomes, centromere)
        return loci

    def _set(self, unit_lengths, reference, genomes, centromere):
        if centromere is not None and not 0 <= centromere < len(unit_lengths):
            raise ValueError("The centromere must be the index of one of the loci")
        self._centromere = None if centromere is None else int(centromere)
        self._unit_lengths = _read_only(unit_lengths, np.int64)
        self._reference = _read_only(reference, np.int64)
        self._genomes = {
            int(u): (_read_only(offsets, np.int32), _read_only(num_units, np.int32))
            for u, (offsets, num_units) in genomes.items()
        }

    @property
    def centromere(self):
        """The index of the locus that is the centromere, or None if there is none"""
        return self._centromere

    @property
    def unit_lengths(self):
        """The length of the repeat unit of each locus, in order along the genomes, as a read-only array"""
        return self._unit_lengths

    def arrays(self, u):
        """
        The loci of genome ``u`` as arrays: the start of each locus (made from the offsets
        kept), and its number of units (read-only), with their unit lengths in
        :attr:`unit_lengths`
        """
        offsets, num_units = self._genomes[u]
        return self._reference + offsets, num_units

    def subset(self, nodes):
        """The loci of the given genomes (node IDs)"""
        return Loci._from_offsets(
            self._unit_lengths,
            self._reference,
            {int(u): self._genomes[int(u)] for u in nodes},
            centromere=self._centromere,
        )

    def __getitem__(self, u):
        starts, num_units = self.arrays(u)
        return list(zip(starts.tolist(), self._unit_lengths.tolist(), num_units.tolist()))

    def __iter__(self):
        return iter(self._genomes)

    def __len__(self):
        return len(self._genomes)


def _read_only(values, dtype):
    view = np.asarray(values, dtype=dtype).view()
    view.flags.writeable = False
    return view
