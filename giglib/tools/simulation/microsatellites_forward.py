"""
A forward-time simulator with microsatellites (and optionally a centromere), which places
crossovers using chains of homology (see :mod:`giglib.tools.homology`).
"""

import numpy as np

import giglib as gigl
from giglib.tools import recombination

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
    at least ``min_chain_length`` positions long, whose blocks are separated by gaps of at
    most ``max_gap`` positions (see :ref:`sec_design_homology`), and never inside a
    microsatellite. So crossovers are allelic, however many repeat units the parents
    carry. The simulator records where the microsatellites are in each genome (in
    ``self.loci``), as it is what creates them.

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
    microsatellites in ``self.loci``, as the last locus. Tracking it in each genome is the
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
        sample_crossovers=False,
        skip_validate=False,
        initial_sizes=None,
    ):
        super().__init__(skip_validate=skip_validate, initial_sizes=initial_sizes)
        if centromere_mean_units < 1:
            raise ValueError("centromere_mean_units must be at least 1")
        # The microsatellites in order, then the centromere (if any), so that the
        # centromere is the last locus
        self.founder_loci = sorted(loci)
        if centromere is not None:
            if centromere[1] < 1 or centromere[2] < 1:
                raise ValueError("A centromere must have at least one unit, of at least one position")
            self.founder_loci.append(tuple(centromere))
        self.has_centromere = centromere is not None
        in_order = sorted(self.founder_loci)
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
        self.loci = {}  # node: list of [locus_id, start, unit_length, num_units], in order
        self._intervals_of = {}  # node: (its loci, their intervals), see _loci_intervals

    def initialise_population(self, time, size, seq_lens, node_flags=None):
        if set(seq_lens) != {0}:
            raise ValueError("This simulator only supports a single chromosome (0)")
        if any(position + unit * num > seq_lens[0] for position, unit, num in self.founder_loci):
            raise ValueError("Microsatellite loci must be within the sequence")
        pop = super().initialise_population(time, size, seq_lens, node_flags)
        self.loci = {}
        for nodes in pop.values():
            for u in nodes:
                # In order along the genome
                self.loci[u] = sorted([[i, *locus] for i, locus in enumerate(self.founder_loci)], key=lambda x: x[1])
        return pop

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
        constructor are ignored. A centromere isn't supported yet.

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
        from giglib.tools import indels

        if self.has_centromere:
            raise ValueError("Starting from a tree sequence doesn't support a centromere yet")
        gig, loci = indels._from_tree_sequence_with_microsatellite_loci(ts, microsatellites)
        founders = [int(u) for u in gig.sample_nodes().ids]
        return self.run_from_graph(
            gig, {u: loci[u] for u in founders}, gens, num_diploids=num_diploids, random_seed=random_seed
        )

    def run_from_graph(self, gig, loci, gens, *, num_diploids=None, random_seed=None):
        """
        Continue a population given as a GIG forward in time, for ``gens`` generations, for
        example the output of an earlier simulation, or a tree sequence converted once and
        continued several times. The founders are the nodes in ``loci``, which must be in
        pairs that are the two genomes of an individual (a diploid), at time 0, each with a
        single chromosome (0), and their ancestry (and
        mutations) are kept, so homology between them is found through it. A GIG doesn't
        record where the microsatellites are, so they are given in ``loci`` (e.g. from
        :meth:`loci_of`, for the genomes of an earlier simulation). The microsatellite loci
        given to the constructor are ignored. A centromere isn't supported yet.

        :param giglib.Graph gig: The population to start from
        :param dict loci: For each founder (a node ID), its microsatellites, as a list of
            ``(start, unit_length, num_units)`` tuples in its coordinates, in order along the
            genome, and the same number for every founder: the ``i``-th microsatellite of
            each founder is the same locus
        :param int gens: The number of generations to simulate
        :param int num_diploids: The number of diploids in each generation (default: the
            number of founders)
        :param int random_seed: The random seed
        :return: A GIG, of the founders' ancestry and the simulated generations
        :rtype: giglib.Graph
        """
        if self.has_centromere:
            raise ValueError("Starting from a GIG doesn't support a centromere yet")
        founders = sorted(int(u) for u in loci)
        if len(founders) == 0:
            raise ValueError("There must be at least one founder (in loci)")
        if len({len(founder_loci) for founder_loci in loci.values()}) > 1:
            raise ValueError("Each founder must have the same microsatellites, in the same order")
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
        self.loci = {u: [[i, *locus] for i, locus in enumerate(loci[u])] for u in founders}
        self.founder_loci = [tuple(locus) for locus in loci[founders[0]]]
        if num_diploids is None:
            num_diploids = len(self.pop)
        return self.run_more(num_diploids, gens)

    def loci_of(self, u):
        """
        The microsatellites of a genome of this simulation (a node ID), as a list of
        ``(start, unit_length, num_units)`` tuples in order along it, e.g. to continue the
        simulation's output with :meth:`run_from_graph`
        """
        return [tuple(locus[1:]) for locus in self.loci[u]]

    def add_founder_iedges(self, u, chromosome, length):
        """
        As for the base class, but each unit of the centromere (if any) inherits the same
        unit of the grand MRCA, so that the founders' centromeres are arrays of copies of a
        single unit, all homologous to each other
        """
        if not self.has_centromere:
            super().add_founder_iedges(u, chromosome, length)
            return
        start, unit, num = self.founder_loci[-1]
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

    def _in_locus(self, u, x):
        return any(start <= x < start + unit * num for _, start, unit, num in self.loci[u])

    def find_crossover(self, mum, dad):
        """
        Choose where to break ``mum`` and ``dad`` for a crossover, and return the two
        breaks (each between two positions), using the rules of
        :func:`~giglib.tools.recombination.allowed_crossovers`: in a long enough chain of
        homology, in the same orientation in both parents, and not in a microsatellite of
        either parent. One is chosen uniformly from all the allowed breaks, or, with
        ``sample_crossovers``, by proposing breaks of ``mum`` uniformly until one is allowed
        (:func:`~giglib.tools.recombination.sample_crossover`).
        """
        if self.sample_crossovers:
            breaks = recombination.sample_crossover(
                self.tables,
                mum,
                dad,
                self.rng,
                u_length=self.tables.iedges.max_pos_as_child(mum, chromosome=0),
                v_length=self.tables.iedges.max_pos_as_child(dad, chromosome=0),
                min_chain_length=self.min_chain_length,
                max_gap=self.max_gap,
                u_excluded=self._loci_intervals(mum),
                v_excluded=self._loci_intervals(dad),
            )
        else:
            allowed = recombination.allowed_crossovers(
                self.tables,
                mum,
                dad,
                min_chain_length=self.min_chain_length,
                max_gap=self.max_gap,
                u_excluded=self._loci_intervals(mum),
                v_excluded=self._loci_intervals(dad),
            )
            breaks = recombination.random_crossover(allowed, self.rng)
        if breaks is None:
            raise ValueError(f"No place for a crossover between {mum} and {dad}")
        return breaks

    def _loci_intervals(self, u):
        # The loci of a genome are set when it is born, and are in order and don't overlap,
        # so their intervals are found once, already normalised (as sample_crossover needs)
        loci = self.loci[u]
        if self._intervals_of.get(u, (None,))[0] is not loci:
            self._intervals_of[u] = (loci, [(start, start + unit * num) for _, start, unit, num in loci])
        return self._intervals_of[u][1]

    def add_inheritance_paths(self, parent_nodes, child, _):
        mum, dad = parent_nodes
        mum_break, dad_break = self.find_crossover(mum, dad)
        breaks = {mum: mum_break, dad: dad_break}
        # Choose at random which parent gives the left of the child's genome
        left_parent, right_parent = (mum, dad) if self.rng.random() < 0.5 else (dad, mum)
        left_break, right_break = breaks[left_parent], breaks[right_parent]
        right_length = self.tables.iedges.max_pos_as_child(right_parent, chromosome=0)
        # The child's genome, as a list of [parent, parent_start, length] segments in order
        segments = [
            segment
            for segment in ([left_parent, 0, left_break], [right_parent, right_break, right_length - right_break])
            if segment[2] > 0
        ]
        # Loci to the left of the break come from the left parent, and to the right of it
        # from the right parent (shifted to the child's coordinates), kept in order along
        # the genome
        loci = [list(locus) for locus in self.loci[left_parent] if locus[1] < left_break]
        loci += [
            [i, start - right_break + left_break, unit, num]
            for i, start, unit, num in self.loci[right_parent]
            if start >= right_break
        ]
        if sorted(locus[0] for locus in loci) != list(range(len(self.founder_loci))):
            raise AssertionError("A crossover was not allelic: each microsatellite must be inherited once")
        centromere_id = len(self.founder_loci) - 1 if self.has_centromere else None
        shift = 0
        for locus in loci:
            locus[1] += shift
            if locus[0] == centromere_id:
                shift += self._mutate_centromere(segments, locus)
                continue
            # Mutations: gain or lose one repeat unit, at the end of the locus
            _, start, unit, num = locus
            if self.rng.random() < self.mutation_rate:
                end = start + unit * num
                if self.rng.random() < 0.5:  # expansion: copy the last unit from the parent
                    parent, parent_start = _segment_source(segments, end - unit)
                    i = _split_segments(segments, end)
                    segments.insert(i, [parent, parent_start, unit])
                    locus[3] += 1
                    shift += unit
                elif num > 1:  # contraction: delete the last unit
                    i = _split_segments(segments, end - unit)
                    j = _split_segments(segments, end)
                    del segments[i:j]
                    locus[3] -= 1
                    shift -= unit
        self.loci[child] = loci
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

    def _mutate_centromere(self, segments, locus):
        """
        With probability ``centromere_rate``, copy or delete a run of units of the
        centromere ``locus`` (in place, and in ``segments``), and return the change in
        the genome's length
        """
        _, start, unit, num = locus
        if self.rng.random() >= self.centromere_rate:
            return 0
        if self.rng.random() < 0.5:  # a tandem duplication of units j to j + k - 1
            k = _geometric_at_most(self.rng, self.centromere_mean_units, num)
            j = int(self.rng.integers(num - k + 1))
            left, right = start + j * unit, start + (j + k) * unit
            i = _split_segments(segments, left)
            end = _split_segments(segments, right)
            segments[end:end] = [list(segment) for segment in segments[i:end]]
            locus[3] += k
            return k * unit
        if num == 1:  # the last unit is never deleted
            return 0
        k = _geometric_at_most(self.rng, self.centromere_mean_units, num - 1)
        j = int(self.rng.integers(num - k + 1))
        i = _split_segments(segments, start + j * unit)
        end = _split_segments(segments, start + (j + k) * unit)
        del segments[i:end]
        locus[3] -= k
        return -k * unit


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
