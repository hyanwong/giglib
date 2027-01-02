"""
A forward-time simulator with microsatellites (and optionally a centromere), which places
crossovers using chains of homology (see :mod:`giglib.tools.homology`).
"""

import collections.abc

import numpy as np

import giglib as gigl
from giglib.tools import annotations, indels, recombination

from .crossovers import DTWF_crossover_sim, segment_iedges, segment_source, split_segments


class DTWF_microsatellite_sim(DTWF_crossover_sim):
    """
    A simple simulator, mainly intended as a test harness for the homology algorithms in
    :mod:`giglib.tools.homology` (it generates genomes with many small differences in
    length, and many small tandem copies), rather than as a realistic model.

    A DTWF simulator with one crossover per chromosome per meiosis (see
    :class:`~giglib.tools.simulation.crossovers.DTWF_crossover_sim`), and microsatellites:
    loci of tandem repeat units whose number changes by one with probability
    ``mutation_rate`` per locus per meiosis (see :issue:`202`). An expansion copies the
    last repeat unit of the locus from the parent (so the copy's homology is recorded,
    as for slippage), and a contraction deletes the last repeat unit.

    Crossovers are only placed in *chains* of homology between the two parental genomes
    that span at least ``min_chain_length`` positions (of the parent the break is proposed
    in), whose blocks are separated by gaps of at most ``max_gap`` positions (see
    :ref:`sec_design_homology`). Crossovers can fall inside a microsatellite, where the
    two parents' breaks can be at different repeat units (an *unequal crossover*), which
    changes the child's number of units, as well as slippage. The simulator records where
    the microsatellites are in each genome (in :attr:`loci`), mapping each parent's loci
    into the child at each crossover, so that slippage can choose which to change (see
    :issue:`399`, which plans to find them from the graph instead).

    A *centromere* can also be given: a long array of repeat units, which has its own rate
    of crossovers (``centromere_recombination_rate``, 0 by default), and changes by several units at a time,
    as a stand-in for the unequal exchange and gene conversion by which real centromeric
    arrays evolve. With probability ``centromere_rate`` per meiosis, a run of ``k``
    consecutive units, starting at a random unit, is either copied (a tandem duplication,
    inserted after the run) or deleted (never all of the array), with equal probability,
    where ``k`` is drawn from a geometric distribution with mean ``centromere_mean_units``
    (and drawn again if it is too long). In the founders, every unit of the centromere is a
    copy of the same unit of their common ancestor (the default homology root, at time +inf, which is
    kept in the output), so all the units are homologous. The centromere is recorded with the
    microsatellites in :attr:`loci`. Tracking it in each genome is the
    same as defining it on the founders and inheriting it through homology (see
    :ref:`sec_design_annotations`).

    :param list loci: The microsatellites, as a list of ``(position, unit_length,
        num_units)`` tuples in the coordinates of the founding genomes, on chromosome 0, or
        for several chromosomes, a dict mapping each chromosome to such a list. They must not
        overlap
    :param float mutation_rate: The probability that a locus gains or loses a repeat unit
        in each meiosis (with equal probability, but never losing its last unit)
    :param int min_chain_length: The shortest chain of homology in which a crossover can
        be placed
    :param int max_gap: The largest gap between consecutive blocks of a chain
    :param tuple centromere: The centromere, as a ``(position, unit_length, num_units)``
        tuple in the coordinates of the founding genomes, on chromosome 0, which must not overlap the
        microsatellites (default: None, for no centromere)
    :param float centromere_rate: The probability that the centromere changes in each
        meiosis (default: 0)
    :param float centromere_mean_units: The mean number of units copied or deleted when
        the centromere changes (default: 1)
    :param float centromere_recombination_rate: The rate of crossovers in the centromere,
        relative to the rest of the genome (whose rate is 1: only relative rates matter, as
        there is one crossover per meiosis). Every unit of the centromere traces up to the
        same unit of a root (the default homology root, or the centromere's repeat ancestor), which is
        given this rate in a recombination map when the founders are made (making it a *map
        node*, see :class:`~giglib.tools.recombination.RecombinationRates`), so every copy
        of the unit inherits it, however the array expands or contracts. Continuing a GIG
        uses the maps it has instead (see :meth:`run_from_graph`) (default: 0, for no
        crossovers in the centromere)
    :param bool sample_crossovers: If True (default), place each crossover by proposing
        breaks and checking the homology near each
        (:func:`~giglib.tools.recombination.sample_crossover`). If False, find all the
        homology between the parents and choose from every allowed crossover
        (:func:`~giglib.tools.recombination.allowed_crossovers`): exact, and a reference for
        sampling, but much slower as the ancestry grows, and with a centromere whose
        ``centromere_recombination_rate`` isn't zero (as the homology between all its
        units is then found)
    :param bool require_crossover: As for the base class (default False)
    :param int simplify_interval: If given, simplify the tables every this many
        generations, with a horizon at the founders, so that their ancestry isn't traced
        again each time (see
        :class:`~giglib.tools.simulation.dtwf.DTWF_simulator`), and fully at the end
    :param int full_simplify_interval: If given, simplify the tables fully every this
        many generations (and at the end)
    """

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
        centromere_recombination_rate=0,
        sample_crossovers=True,
        require_crossover=False,
        skip_validate=False,
        initial_sizes=None,
        simplify_interval=None,
        full_simplify_interval=None,
    ):
        super().__init__(
            min_chain_length=min_chain_length,
            max_gap=max_gap,
            sample_crossovers=sample_crossovers,
            require_crossover=require_crossover,
            skip_validate=skip_validate,
            initial_sizes=initial_sizes,
            simplify_interval=simplify_interval,
            full_simplify_interval=full_simplify_interval,
        )
        if centromere_mean_units < 1:
            raise ValueError("centromere_mean_units must be at least 1")
        if not isinstance(loci, collections.abc.Mapping):
            loci = {0: loci}
        # Each locus as (chromosome, position, unit_length, num_units): the microsatellites
        # in order, then the centromere (if any, on chromosome 0), so that the centromere is
        # the last locus. (A provenance record has the chromosomes as strings and the loci as
        # lists, hence int(), and a tuple for each locus)
        self._founder_loci = sorted((int(c), *locus) for c, on_c in loci.items() for locus in on_c)
        if centromere is not None:
            if centromere[1] < 1 or centromere[2] < 1:
                raise ValueError("A centromere must have at least one unit, of at least one position")
            self._founder_loci.append((0, *centromere))
        self.has_centromere = centromere is not None
        in_order = sorted(self._founder_loci)
        if any(position < 0 for _, position, _, _ in in_order):
            raise ValueError("Microsatellite loci must be within the sequence")
        for (chromosome, position, unit, num), next_locus in zip(in_order, in_order[1:]):
            if chromosome == next_locus[0] and position + unit * num > next_locus[1]:
                raise ValueError("Microsatellite loci must not overlap")
        self.mutation_rate = mutation_rate
        self.centromere_rate = centromere_rate
        self.centromere_mean_units = centromere_mean_units
        if not centromere_recombination_rate >= 0:
            raise ValueError("centromere_recombination_rate must be non-negative")
        self.centromere_recombination_rate = centromere_recombination_rate
        self._set_loci_order(self._founder_loci)
        # For each node, its loci as arrays in order: the offset of each from its reference
        # start (self._reference, shared by all genomes), and its number of units (see Loci)
        self._reference = np.zeros(0, dtype=np.int64)
        self._loci = {}
        self._loci_snapshot = None  # the Loci returned by loci, until _loci changes

    def initialise_population(self, time, size, seq_lens, node_flags=None):
        pop = super().initialise_population(time, size, seq_lens, node_flags)
        for chromosome, position, unit, num in self._founder_loci:
            if chromosome not in seq_lens or position + unit * num > seq_lens[chromosome]:
                raise ValueError("Microsatellite loci must be within the sequence")
        self._set_loci_order(self._founder_loci)
        in_order = sorted(self._founder_loci)
        self._reference = np.array([start for _, start, _, _ in in_order], dtype=np.int64)
        offsets = np.zeros(len(in_order), dtype=np.int32)
        nums = np.array([num for *_, num in in_order], dtype=np.int32)
        self._loci = {u: (offsets, nums) for nodes in pop.values() for u in nodes}
        self._loci_snapshot = None
        # The loci in the coordinates of the default homology root, the anchor that every
        # copy of them descends from, so they can be found again from the GIG alone (see
        # microsatellite_loci). Every unit of the centromere descends from its first unit
        anchored = [
            {"left": start, "right": start + unit * num, "chromosome": chromosome, "unit_length": unit}
            for chromosome, start, unit, num in self._founder_loci[: len(self._founder_loci) - self.has_centromere]
        ]
        if self.has_centromere:
            _, start, unit, _ = self._founder_loci[-1]
            anchored.append({"left": start, "right": start + unit, "unit_length": unit, "centromere": True})
        _add_metadata(self.tables, self.default_homology_root, "microsatellites", anchored)
        if self.has_centromere:
            # Every genome is a copy of the default homology root, so the centromere's units all trace
            # to its unit at the centromere's position, the only lineage end
            self._centromere_map(
                self.tables, self.default_homology_root, self._founder_loci[-1][1], seq_lens[0], max(seq_lens) + 1
            )
            self._rates = None  # (as a map node was made)
        return pop

    def new_population(self, time, size=None, recombination_rate=0, node_flags=None):
        super().new_population(time, size, recombination_rate, node_flags)
        # Keep only the loci of the new generation: the parents' are no longer needed
        self._loci = {u: self._loci[u] for nodes in self.pop.values() for u in nodes}
        self._loci_snapshot = None

    def _remap_nodes(self, node_map, current):
        super()._remap_nodes(node_map, current)
        # Only the current population's loci are needed for the next generation
        self._loci = {int(node_map[u]): self._loci[u] for u in current}
        self._loci_snapshot = None

    def _set_loci_order(self, founder_loci):
        # Every genome has the same loci, in the same order along it (a crossover in a locus
        # joins the two parents' pieces of it into one),
        # with the same unit lengths: so the unit lengths, and which locus is the centromere
        # (the last of founder_loci, if any), are kept once, for all genomes
        in_order = sorted(founder_loci)
        self._chromosomes = np.array([chromosome for chromosome, _, _, _ in in_order], dtype=np.int64)
        self._units = np.array([unit for _, _, unit, _ in in_order], dtype=np.int64)
        self._centromere_index = in_order.index(founder_loci[-1]) if self.has_centromere else None

    @property
    def loci(self):
        """
        The microsatellites (and centromere, if any) of each genome of the current
        generation, as :class:`Loci`: e.g. ``sim.loci[u]`` is a list of ``(start,
        unit_length, num_units)`` tuples, in order along genome ``u`` (chromosome by chromosome,
        the chromosome of each being in :attr:`Loci.chromosomes`). Only the current
        generation's are kept, as a cache of what the ancestry gives (the parents' are
        dropped once their children are added). Every genome has the same loci, in the same
        order (a crossover in a locus joins the two parents' pieces of it into one), so the
        ``i``-th locus of each genome is the same
        locus, and :attr:`Loci.centromere` says which, if any, is the centromere. To
        continue a simulation with :meth:`run_from_graph`, give it these loci (the founders
        must be at time 0).

        It is a snapshot, which doesn't change as the simulation continues, and is made
        once each time the loci change, so reading it repeatedly is cheap.

        :rtype: Loci
        """
        if self._loci_snapshot is None:
            self._loci_snapshot = Loci._from_offsets(
                self._units,
                self._reference,
                self._loci,
                centromere=self._centromere_index,
                chromosomes=self._chromosomes,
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
        given = {"microsatellites": dict(microsatellites)}  # (for the record: without the centromere added)
        centromere = None
        if self.has_centromere:
            ts, microsatellites, centromere = self._with_centromere(ts, microsatellites)
        gig, (samples, unit_lengths, reference, offsets, num_units) = (
            indels._from_tree_sequence_with_microsatellite_loci(ts, microsatellites)
        )
        if self.has_centromere:
            # The centromere's units all trace to its repeat ancestor, whose genome is one
            # unit; and every lineage must end at a map node, as msprime's roots (and roots
            # of inserted positions) do. (Repeat ancestors are at time +inf, and their
            # metadata gives the position of their microsatellite.)
            tables = gig.dump_tables()
            _, position, unit, _ = self._founder_loci[-1]
            (ancestor,) = (a for a in annotations.anchored(gig, "microsatellites") if a.info["position"] == position)
            self._centromere_map(tables, ancestor.node, 0, unit)
            _add_metadata(tables, ancestor.node, "microsatellites", [{**ancestor.info, "centromere": True}])
            recombination.flag_lineage_ends(tables)
            gig = tables.graph()
        loci = Loci._from_offsets(
            unit_lengths,
            reference,
            {u: (offsets[i], num_units[i]) for i, u in enumerate(samples)},
            centromere=centromere,
        )
        arguments = self._run_from_graph(gig, gens, loci, num_diploids, random_seed)
        self._record_run("run_from_tree_sequence", **given, **arguments)
        return self.output_graph()

    def _with_centromere(self, ts, microsatellites):
        """
        The tree sequence with the centromere given to the constructor as a site with
        ``num_units`` repeats (and no mutations) at its position, the microsatellites
        including it, and the index of the centromere among the loci of the result
        """
        _, position, unit, num = self._founder_loci[-1]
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

    def run_from_graph(self, gig, gens, *, loci=None, num_diploids=None, random_seed=None):
        """
        Continue a population given as a GIG forward in time, for ``gens`` generations, for
        example the output of an earlier simulation, or a tree sequence converted once and
        continued several times. The founders must be in pairs that are the two genomes of
        an individual (a diploid), at time 0, each with the same chromosomes, and their
        ancestry (and mutations) are kept, so homology between them is found through it.

        By default, the founders are the sample nodes at time 0 (e.g. the last generation of
        an earlier simulation), and their microsatellites (and centromere, if any) are worked
        out from the GIG alone, with :func:`microsatellite_loci`, so a GIG saved by this
        simulator is enough to resume it. Alternatively, the founders and their loci can be
        given in ``loci`` (e.g. ``sim.loci.subset(founders)``, from :attr:`loci` of an
        earlier simulation), which is quicker, as nothing is traced. The microsatellite loci
        and centromere given to the constructor are ignored (though ``centromere_rate`` and
        ``centromere_mean_units`` are used).

        Recombination rates are those of the GIG's map nodes (see
        :class:`~giglib.tools.recombination.RecombinationRates`), e.g. as an earlier
        simulation with a centromere made them, so ``centromere_recombination_rate`` is
        ignored too. If the GIG has map nodes, every lineage must end at one, or placing a
        crossover raises an error; if it has none, the rates are uniform.

        :param giglib.Graph gig: The population to start from
        :param int gens: The number of generations to simulate
        :param Loci loci: The founders, and the microsatellites of each, in its coordinates
            (default: None, for the sample nodes at time 0, with their loci worked out from
            the GIG)
        :param int num_diploids: The number of diploids in each generation (default: the
            number of founders)
        :param int random_seed: The random seed
        :return: A GIG, of the founders' ancestry and the simulated generations
        :rtype: giglib.Graph
        """
        arguments = self._run_from_graph(gig, gens, loci, num_diploids, random_seed)
        self._record_run("run_from_graph", **arguments)
        return self.output_graph()

    def _run_from_graph(self, gig, gens, loci, num_diploids, random_seed):
        """
        Run from a GIG (see :meth:`run_from_graph`), and return the arguments of the run for
        its provenance record (the founders, rather than their loci)
        """
        if loci is None:
            loci = microsatellite_loci(gig, self._sample_founders(gig))
        if not isinstance(loci, Loci):
            raise TypeError("loci must be a Loci, e.g. sim.loci.subset(founders) from an earlier simulation")
        founders = sorted(loci)
        # The simulation never loses the last unit of a microsatellite, and expands one by
        # copying its last unit, so each must have one (e.g. not missing data in a founder)
        if any(np.any(loci.arrays(u)[1] < 1) for u in founders):
            raise ValueError("Each microsatellite of each founder must have at least one unit")
        random_seed = self._start_from_graph(gig, founders, random_seed)
        # (The founders all have the same chromosomes, checked above)
        if set(loci.chromosomes.tolist()) - set(gig.tables.iedges.chromosomes_as_child(founders[0])):
            raise ValueError("Each locus must be on a chromosome of the founders")
        # (The loci given to the constructor are kept, for starting from a tree sequence or
        # from identical founders later: these founders' loci only replace them while running)
        self._units = loci.unit_lengths
        self._chromosomes = loci.chromosomes
        self._centromere_index = loci.centromere
        self._reference = loci._reference
        self._loci = {u: loci._genomes[u] for u in founders}
        self._loci_snapshot = None
        if num_diploids is None:
            num_diploids = len(self.pop)
        self._continue(num_diploids, gens)
        return {"founders": founders, "gens": gens, "num_diploids": num_diploids, "random_seed": random_seed}

    def _centromere_map(self, tables, node, position, end, num_chromosomes=1):
        """
        Make ``node`` of ``tables`` a map node, whose map gives its unit at ``position`` of
        chromosome 0 (the unit that every unit of the centromere traces to) the centromere's
        rate, and its other positions, up to ``end``, the default rate (1), as it does any
        other of its ``num_chromosomes`` chromosomes
        """
        unit = self._founder_loci[-1][2]
        breaks = sorted({0, position, position + unit, end})
        rates = [self.centromere_recombination_rate if left == position else 1 for left in breaks[:-1]]
        row = tables.nodes[node]
        metadata = row.metadata if isinstance(row.metadata, dict) else {}
        maps = [{"position": breaks, "rate": rates}] + [1] * (num_chromosomes - 1)
        metadata = {**metadata, "recombination_rate": maps}
        flags = row.flags | gigl.NODE_HAS_RECOMBINATION_RATE
        tables.nodes[node] = row._replace(flags=flags, metadata=metadata)

    def add_founder_iedges(self, u, chromosome, length):
        """
        As for the base class, but each unit of the centromere (if any, on chromosome 0) inherits the same
        unit of the default homology root, so that the founders' centromeres are arrays of copies of a
        single unit, all homologous to each other
        """
        if not self.has_centromere or chromosome != 0:
            super().add_founder_iedges(u, chromosome, length)
            return
        _, start, unit, num = self._founder_loci[-1]
        end = start + unit * num
        pieces = [(0, start, 0)]  # (child_left, child_right, parent_left)
        pieces += [(start + k * unit, start + (k + 1) * unit, start) for k in range(num)]
        pieces.append((end, length, end))
        for child_left, child_right, parent_left in pieces:
            if child_right > child_left:
                self.add_iedge_row(
                    u,
                    self.default_homology_root,
                    child_left=child_left,
                    child_right=child_right,
                    parent_left=parent_left,
                    parent_right=parent_left + child_right - child_left,
                    child_chromosome=chromosome,
                    parent_chromosome=chromosome,
                )

    def _child_loci(self, left_parent, left_break, right_parent, right_break, on):
        """
        The loci ``on`` (the indexes of those on a chromosome) of a child whose chromosome is
        made of ``left_parent`` up to ``left_break`` and then ``right_parent`` from
        ``right_break``, as arrays of the start of each (in the child's
        coordinates) and its number of units, before any mutations. Each parent's loci are
        mapped into the child: the parts before the left parent's break, and after the right
        parent's. A locus cut by the crossover has a piece from each parent, which join into
        one array: of a different number of units from either parent's, if their breaks are
        at different units (an unequal crossover). An AssertionError is raised if the result
        isn't a valid set of loci (e.g. a locus lost, or inherited twice).
        """
        units, reference = self._units[on], self._reference[on]
        left_offsets, left_nums = (values[on] for values in self._loci[left_parent])
        right_offsets, right_nums = (values[on] for values in self._loci[right_parent])
        left_starts = reference + left_offsets
        right_starts = reference + right_offsets
        shift = left_break - right_break  # from the right parent's coordinates to the child's
        # The piece of each locus that each parent gives the child (empty if none)
        from_left = (left_starts, np.minimum(left_starts + units * left_nums, left_break))
        from_right = (np.maximum(right_starts, right_break) + shift, right_starts + units * right_nums + shift)
        in_left, in_right = from_left[1] > from_left[0], from_right[1] > from_right[0]
        if not np.all(in_left | in_right):
            raise AssertionError("A crossover lost a locus")
        if np.any(in_left & in_right & (from_left[1] != from_right[0])):
            raise AssertionError("A locus was inherited from both parents, in pieces that aren't adjacent")
        starts = np.where(in_left, from_left[0], from_right[0])
        ends = np.where(in_right, from_right[1], from_left[1])
        lengths = ends - starts
        if np.any(lengths % units) or np.any(starts[1:] < ends[:-1]):
            raise AssertionError("A crossover gave a locus that isn't a whole number of units, or loci out of order")
        return starts, lengths // units

    def plan_inheritance(self, parent_nodes, _, rng):
        """
        Plan a child genome: its loci (as offsets from the reference starts, and numbers of
        units), and its iedges, from a crossover on each chromosome between the two parent
        genomes, with mutations at its microsatellites (and centromere)
        """
        all_starts = np.zeros(len(self._units), dtype=np.int64)
        all_nums = np.zeros(len(self._units), dtype=np.int64)
        iedges = []
        for chromosome in self.chromosomes(parent_nodes):
            on = np.flatnonzero(self._chromosomes == chromosome)  # the loci on this chromosome
            left_parent, left_break, right_parent, right_break, segments = self.crossover_segments(
                parent_nodes, rng, chromosome
            )
            starts, nums = self._child_loci(left_parent, left_break, right_parent, right_break, on)
            units = self._units[on]
            centromere = None  # the index of the centromere among these loci, if it is one of them
            if self._centromere_index is not None and self._chromosomes[self._centromere_index] == chromosome:
                centromere = int(np.searchsorted(on, self._centromere_index))
            # Mutations: the number of microsatellites that change is drawn at once (rather than
            # testing each), and only those are visited, in order along the chromosome, with the
            # centromere (which changes with its own probability)
            num_loci = len(starts)
            microsatellites = num_loci - (centromere is not None)
            chosen = rng.choice(microsatellites, rng.binomial(microsatellites, self.mutation_rate), replace=False)
            if centromere is not None:
                chosen[chosen >= centromere] += 1  # skip over the centromere
                chosen = np.append(chosen, centromere)
            changes = np.zeros(num_loci, dtype=np.int64)  # the change in length at each locus
            shift = 0  # the change in length before the current locus
            for index in np.sort(chosen).tolist():
                start, unit, num = int(starts[index]) + shift, int(units[index]), int(nums[index])
                if index == centromere:
                    num_change = self._mutate_centromere(segments, start, unit, num, rng)
                else:
                    num_change = self._mutate_microsatellite(segments, start, unit, num, rng)
                nums[index] += num_change
                changes[index] = num_change * unit
                shift += num_change * unit
            # Each locus moves by the changes in length of the loci before it
            all_starts[on] = starts + np.cumsum(changes) - changes
            all_nums[on] = nums
            iedges += segment_iedges(segments, chromosome)
        loci = (indels._as_int32(all_starts - self._reference), indels._as_int32(all_nums))
        return loci, iedges

    def add_inheritance(self, child, plan):
        loci, iedges = plan
        self._loci[child] = loci
        self._loci_snapshot = None
        super().add_inheritance(child, iedges)

    def _mutate_microsatellite(self, segments, start, unit, num, rng):
        """
        Gain or lose one repeat unit (with equal probability, but never the last), at the
        end of the microsatellite at ``start`` (in ``segments``), and return the change in
        its number of units. An expansion copies the last unit from the parent.
        """
        end = start + unit * num
        if rng.random() < 0.5:
            parent, parent_start, chromosome = segment_source(segments, end - unit)
            i = split_segments(segments, end)
            segments.insert(i, [parent, parent_start, unit, False, chromosome])
            return 1
        if num > 1:
            i = split_segments(segments, end - unit)
            j = split_segments(segments, end)
            del segments[i:j]
            return -1
        return 0

    def _mutate_centromere(self, segments, start, unit, num, rng):
        """
        With probability ``centromere_rate``, copy or delete a run of units of the
        centromere at ``start`` (in ``segments``), and return the change in its number of
        units
        """
        if rng.random() >= self.centromere_rate:
            return 0
        if rng.random() < 0.5:  # a tandem duplication of units j to j + k - 1
            k = _geometric_at_most(rng, self.centromere_mean_units, num)
            j = int(rng.integers(num - k + 1))
            left, right = start + j * unit, start + (j + k) * unit
            i = split_segments(segments, left)
            end = split_segments(segments, right)
            segments[end:end] = [list(segment) for segment in segments[i:end]]
            return k
        if num == 1:  # the last unit is never deleted
            return 0
        k = _geometric_at_most(rng, self.centromere_mean_units, num - 1)
        j = int(rng.integers(num - k + 1))
        i = split_segments(segments, start + j * unit)
        end = split_segments(segments, start + (j + k) * unit)
        del segments[i:end]
        return -k


def _add_metadata(tables, node, key, value):
    """Set ``key`` of the metadata of ``node`` (a dict, made if there is none) to ``value``"""
    row = tables.nodes[node]
    metadata = row.metadata if isinstance(row.metadata, dict) else {}
    tables.nodes[node] = row._replace(metadata={**metadata, key: value})


def microsatellite_loci(gig, nodes):
    """
    The microsatellites (and centromere, if any) of the given genomes, worked out from the
    GIG alone, e.g. to resume a simulation of :class:`DTWF_microsatellite_sim` from a saved
    GIG: the same as its :attr:`~DTWF_microsatellite_sim.loci`, which is a cache of this.

    Each locus is recorded as an *anchored feature* under ``"microsatellites"``
    (:func:`giglib.tools.annotations.anchored`): an interval of a node at time +inf that
    every unit of the locus, in every genome, descends from, with its ``"unit_length"``
    (and ``"centromere": True`` for the centromere). The anchor is the default homology root
    of identical founders (its interval being the locus itself, or the centromere's first
    unit, as all its units are copies of that), or the locus's own *microsatellite repeat
    ancestor*, whose genome is one unit, when the founders come from a tree sequence (see
    :func:`giglib.tools.indels.from_tree_sequence`). A genome's copy of a locus is then the
    positions that descend from its anchor (:func:`giglib.tools.annotations.descent`).

    :param giglib.Graph gig: The GIG
    :param list nodes: The genomes (node IDs)
    :return: Their loci
    :rtype: Loci
    :raises ValueError: If the GIG records no loci, or the genomes don't all have the same
        loci in the same order (each a contiguous array of whole units)
    """
    nodes = [int(u) for u in nodes]
    features = annotations.anchored(gig, "microsatellites")
    descent = annotations.descent(gig, features, nodes=nodes)
    order, arrays = None, {}
    for u in nodes:
        # Each locus the genome has, as (chromosome, start, number of units, index among the
        # features)
        found = []
        for index, pieces in enumerate(descent[u]):
            if not pieces:
                continue
            chromosomes = {piece.segment.chromosome for piece in pieces}
            if len(chromosomes) != 1:
                raise ValueError(f"A locus of genome {u} is on more than one chromosome")
            start = min(piece.segment.left for piece in pieces)
            end = max(piece.segment.right for piece in pieces)
            positions = sum(piece.segment.right - piece.segment.left for piece in pieces)
            unit = features[index].info["unit_length"]
            if positions != end - start or positions % unit:
                raise ValueError(f"A locus of genome {u} isn't a contiguous array of whole units")
            found.append((chromosomes.pop(), start, positions // unit, index))
        found.sort()
        indexes = [(chromosome, index) for chromosome, _, _, index in found]
        if order is None:
            order = indexes
        if indexes != order:
            raise ValueError(f"Genome {u} doesn't have the same loci, in the same order, as genome {nodes[0]}")
        arrays[u] = ([start for _, start, _, _ in found], [num for _, _, num, _ in found])
    order = order if order is not None else []
    centromeres = [k for k, (_, index) in enumerate(order) if features[index].info.get("centromere")]
    return Loci(
        [features[index].info["unit_length"] for _, index in order],
        arrays,
        centromere=centromeres[0] if centromeres else None,
        chromosomes=[chromosome for chromosome, _ in order],
    )


def _geometric_at_most(rng, mean, limit):
    """
    A number drawn from a geometric distribution (on 1, 2, ...) with the given mean, drawn
    again until it is at most ``limit`` (which must be at least 1)
    """
    while True:
        k = int(rng.geometric(1 / mean))
        if k <= limit:
            return k


class Loci(collections.abc.Mapping):
    """
    The microsatellites (and centromere, if any) of a set of genomes, e.g. of the current
    generation of a simulation (:attr:`DTWF_microsatellite_sim.loci`). As a read-only
    mapping, it gives the loci of each genome (a node ID) as a list of ``(start,
    unit_length, num_units)`` tuples, in order along the genome, chromosome by chromosome,
    and :meth:`arrays` gives them as arrays.

    Every genome has the same loci, in the same order along it, with the same unit lengths,
    on the same chromosomes, so these are kept once, and so that large populations with many microsatellites take
    little memory, each genome's loci are kept as 32-bit integers: the offset of each from
    a reference start shared by all the genomes (which differ only by the indels between
    them, however long the genome), and the number of units.

    :param unit_lengths: The length of the repeat unit of each locus, in order along the
        genomes
    :param dict arrays: For each genome (a node ID), its loci as a pair of arrays: the start
        of each locus, and its number of units, in the same order as ``unit_lengths``
    :param int centromere: The index of the locus that is the centromere, if any (default:
        None, for no centromere)
    :param chromosomes: The chromosome of each locus, in the same order as ``unit_lengths``
        (default: None, for all on chromosome 0)
    """

    def __init__(self, unit_lengths, arrays, *, centromere=None, chromosomes=None):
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
        self._set(unit_lengths, reference, genomes, centromere, chromosomes)

    @classmethod
    def _from_offsets(cls, unit_lengths, reference, genomes, *, centromere=None, chromosomes=None):
        """
        As the constructor, but given each genome's loci as their offsets from the
        ``reference`` starts (as 32-bit integers, which are used as they are)
        """
        loci = cls.__new__(cls)
        loci._set(unit_lengths, reference, genomes, centromere, chromosomes)
        return loci

    def _set(self, unit_lengths, reference, genomes, centromere, chromosomes):
        if centromere is not None and not 0 <= centromere < len(unit_lengths):
            raise ValueError("The centromere must be the index of one of the loci")
        if chromosomes is None:
            chromosomes = np.zeros(len(unit_lengths), dtype=np.int64)
        if len(chromosomes) != len(unit_lengths):
            raise ValueError("There must be a chromosome for each locus")
        self._centromere = None if centromere is None else int(centromere)
        self._chromosomes = _read_only(chromosomes, np.int64)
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
    def chromosomes(self):
        """The chromosome of each locus, in order along the genomes, as a read-only array"""
        return self._chromosomes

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
            chromosomes=self._chromosomes,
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
