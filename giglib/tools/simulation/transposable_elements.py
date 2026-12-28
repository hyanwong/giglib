"""
Two forward-time simulators of a family of transposable elements (TEs), whose copies can copy
themselves to new places in the genome (copy-and-paste transposition), with different rules
for which copies can still do so, and the helpers that work out from a GIG which copies can
(see :ref:`sec_design_simulators_tes`).
"""

import bisect
import math

import numpy as np

from ...graph import Descent
from ...tables import MUTATION_IS_MARK, Segment
from .. import annotations
from .crossovers import DTWF_crossover_sim, copy_segments, segment_iedges, split_segments

#: The mutation flag of a mark made by these simulators (see :ref:`sec_tools`), set as well as
#: :data:`~giglib.MUTATION_IS_MARK`, at the activity site of a copy that is silenced, or (in
#: :class:`DTWF_TE_mark_sim`) that is no longer competent
TE_MARK = np.uint32(1 << 16)

_MARK_FLAGS = MUTATION_IS_MARK | TE_MARK


class _DTWF_TE_base(DTWF_crossover_sim):
    """
    What the two simulators share: one crossover per meiosis, founders whose copies inherit
    from the family's node of origin, transposition, and a cache of something about each
    genome of the current generation (its pieces of the element, or its competent copies),
    made by :meth:`plan_inheritance` in a subclass.

    A copy's *activity site* is the position of its first base (position 0 of the element):
    the left end of a forwards copy, and the right end of a reversed one.
    """

    def __init__(
        self,
        element_length,
        copies,
        *,
        transposition_rate,
        mutation_rate,
        min_chain_length,
        max_gap,
        silencing_rate=0,
        excision_rate=0,
        fitness=None,
        family="TE",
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
        if element_length < 1:
            raise ValueError("element_length must be at least 1")
        self.element_length = element_length
        self._founder_copies = sorted(copies)
        if not self._founder_copies:
            # (with none, nothing can happen, and simplification removes the node of origin)
            raise ValueError("The founders need at least one copy")
        for start, next_start in zip(self._founder_copies, self._founder_copies[1:]):
            if start + element_length > next_start:
                raise ValueError("Copies must not overlap")
        if self._founder_copies[0] < 0:
            raise ValueError("Copies must be within the sequence")
        for name, rate in [
            ("transposition_rate", transposition_rate),
            ("silencing_rate", silencing_rate),
            ("excision_rate", excision_rate),
        ]:
            if not 0 <= rate <= 1:  # (also rejects NaN)
                raise ValueError(f"{name} must be a probability, between 0 and 1")
        if not 0 <= mutation_rate < math.inf:  # (a rate per position, which can exceed 1; also rejects NaN)
            raise ValueError("mutation_rate must be finite and not negative")
        self.transposition_rate = transposition_rate
        self.mutation_rate = mutation_rate
        self.silencing_rate = silencing_rate
        self.excision_rate = excision_rate
        self.fitness = fitness
        self.family = family
        self.origin_node = None
        self._cache = {}  # for each current genome, what the subclass keeps about it

    def _founder_cache(self):
        """
        What the cache holds for each founder, all of whose copies are whole and competent
        """
        raise NotImplementedError

    def initialise_population(self, time, size, seq_lens, node_flags=None):
        self.origin_node = None  # (made when the first founder's iedges are added)
        pop = super().initialise_population(time, size, seq_lens, node_flags)
        if self._founder_copies[-1] + self.element_length > seq_lens[0]:
            raise ValueError("Copies must be within the sequence")
        self._cache = {u: self._founder_cache() for nodes in pop.values() for u in nodes}
        self.validate()  # the founders' iedges (so that e.g. genome_lengths works after 0 generations)
        return pop

    def add_founder_iedges(self, u, chromosome, length):
        """
        The founders all inherit their whole genome from one *founder genome* (a node one
        unit of time above them), which inherits the copies from the node of origin, and
        the rest from the default homology root. So the founders' copies are homologous
        through the node of origin, and each founder has one iedge, however many copies
        there are (rather than one for each copy and each stretch between them, which
        simplification would then have to work through for every founder)
        """
        if self.origin_node is None:
            # The tables have just been cleared, and the default homology root made
            element = {"left": 0, "right": self.element_length, "family": self.family}
            self.origin_node = self.tables.nodes.add_row(time=np.inf, metadata={"transposable_elements": [element]})
            self._founder_genome = self.tables.nodes.add_row(time=self.tables.nodes[u].time + 1)
            pieces = []  # (parent, child_left, child_right, parent_left)
            left = 0
            for start in self._founder_copies:
                pieces.append((self.default_homology_root, left, start, left))
                pieces.append((self.origin_node, start, start + self.element_length, 0))
                left = start + self.element_length
            pieces.append((self.default_homology_root, left, length, left))
            for parent, child_left, child_right, parent_left in pieces:
                if child_right > child_left:
                    self._add_iedge(
                        self._founder_genome,
                        parent,
                        child_left=child_left,
                        child_right=child_right,
                        parent_left=parent_left,
                        chromosome=chromosome,
                    )
        self._add_iedge(u, self._founder_genome, child_left=0, child_right=length, parent_left=0, chromosome=chromosome)

    def _add_iedge(self, child, parent, *, child_left, child_right, parent_left, chromosome):
        """
        Add an iedge between the same chromosome of ``child`` and ``parent``, in the same
        orientation
        """
        self.add_iedge_row(
            child,
            parent,
            child_left=child_left,
            child_right=child_right,
            parent_left=parent_left,
            parent_right=parent_left + child_right - child_left,
            child_chromosome=chromosome,
            parent_chromosome=chromosome,
        )

    def new_population(self, time, size=None, recombination_rate=0, node_flags=None):
        super().new_population(time, size, recombination_rate, node_flags)
        # Keep only the cache of the new generation: the parents' is no longer needed
        self._cache = {u: self._cache[u] for nodes in self.pop.values() for u in nodes}

    def _remap_nodes(self, node_map, current):
        super()._remap_nodes(node_map, current)
        # Once every copy is lost, simplifying fully removes the node of origin
        origin = int(node_map[self.origin_node]) if self.origin_node is not None else -1
        self.origin_node = None if origin == -1 else origin
        self._cache = {int(node_map[u]): self._cache[u] for u in current}

    @property
    def genome_lengths(self):
        """
        The length of each genome of the current generation, as a dict mapping each genome to
        its length. With one family of elements and no other changes in length, a genome's
        length is the founders' length plus the element's length for each copy gained (dead
        or alive, with partial pieces counting in proportion to their length), so it can
        stand in for the total number of copies, which the simulator doesn't keep. (This is
        exact if ``max_gap`` is 0: otherwise a crossover can bridge a small gap, duplicating
        or deleting a few positions)
        """
        lengths = self.tables.iedges.max_pos_as_child  # (the founders inherit from the founder genome)
        return {u: lengths(u) or 0 for nodes in self.pop.values() for u in nodes}

    def parent_weights(self, individuals):
        """
        The fitness of each individual, from its number of competent copies and its genome
        length (each summed over its two genomes), if a ``fitness`` function is given:
        viability selection, as in the classic theory (see :ref:`sec_design_simulators_tes`)
        """
        if self.fitness is None:
            return None
        copies = self.copies
        lengths = self.genome_lengths
        return [
            self.fitness(sum(len(copies[u]) for u in self.pop[i]), sum(lengths[u] for u in self.pop[i]))
            for i in individuals
        ]

    def _transpose(self, segments, copies, rng):
        """
        Each of the competent ``copies`` of a genome made of ``segments`` makes a new copy
        of itself (as segments of the parents) with probability ``transposition_rate``, and
        is excised (left out of the child's genome) with probability ``excision_rate``; then
        the new copies are inserted at random places in random orientations, one after
        another (changing ``segments`` in place). So each copy changes the expected number of
        copies by ``transposition_rate - excision_rate``, whether or not it is excised
        """
        length = self.element_length
        new_copies = [
            copy_segments(segments, start, start + length, reverse=rng.random() < 0.5)
            for start, _ in copies
            if rng.random() < self.transposition_rate
        ]
        if self.excision_rate > 0:
            excised = [start for start, _ in copies if rng.random() < self.excision_rate]
            for start in reversed(excised):  # from the right, so the starts of the others don't move
                i = split_segments(segments, start)
                j = split_segments(segments, start + length)
                del segments[i:j]
        for new_copy in new_copies:
            genome_length = sum(segment[2] for segment in segments)
            i = split_segments(segments, int(rng.integers(genome_length + 1)))
            segments[i:i] = new_copy

    def add_inheritance(self, child, plan):
        cache, iedges, mutations = plan
        self._cache[child] = cache
        super().add_inheritance(child, iedges)
        # In order of position, as the mutations table requires, and a mutation before a
        # mark at the same position
        for position, derived_state, flags in sorted(mutations, key=lambda m: (m[0], m[2])):
            self.tables.mutations.add_row(child, position, derived_state, flags=flags)


class DTWF_TE_sim(_DTWF_TE_base):
    """
    A DTWF simulator with one crossover per meiosis (see
    :class:`~giglib.tools.simulation.crossovers.DTWF_crossover_sim`), and copies of one
    family of transposable elements, each ``element_length`` positions long, in which dead
    copies are *resurrectable*: a dead copy can be repaired by recombination.

    The family has a node of its own (its *node of origin*, ``origin_node``, at time +inf),
    whose genome is the family's element, and whose metadata records the element and its
    family as an anchored feature (see :ref:`sec_tools_annotations`). The founders all
    inherit their genomes from one *founder genome* (a node one unit of time above them),
    each of whose copies inherits the whole element from the node of origin, and the rest
    from the default homology root, so all copies are homologous through the node of
    origin.

    A copy is *competent* (able to transpose) if it is a whole copy of the element, in one
    orientation, and **none of its positions has a mutation on its path back to the node of
    origin**, nor its activity site (its first base) a mark of silencing. So a copy that is
    mutated, or broken by an insertion or by a crossover with part of another copy, can
    become whole and unmutated again through a later crossover ("repair by recombination"):
    the rule is about the history of each position, not of the copy as a whole. In each
    meiosis, after the crossover:

    - **Transposition:** each competent copy makes a new copy of itself with probability
      ``transposition_rate``, inserted at a random place in the child's genome (which can be
      inside another copy, breaking it), in a random orientation.
    - **Excision:** each competent copy is excised with probability ``excision_rate``, left
      out of the child's genome (a deletion, so nothing needs recording). A copy can both
      make a new copy and be excised in the same meiosis.
    - **Mutation:** each unmutated position of the element is hit with probability
      ``1 - exp(-mutation_rate)``, and the mutation is recorded in the GIG, with a random
      derived state. A mutation at a position that is mutated already would change nothing,
      so those aren't simulated.
    - **Silencing:** each competent copy is silenced with probability ``silencing_rate``
      (e.g. by the host), recorded as a mark (with flags :data:`~giglib.MUTATION_IS_MARK`
      and :data:`TE_MARK`) at its activity site. A copy's identity is its activity site,
      so a silenced copy can't be repaired: a copy made whole by recombination takes its
      activity site, and its fate, from one of the copies it is made from.

    As any piece of the element might become part of a competent copy later, the simulator
    keeps every unmutated *piece* of the element in each genome of the current generation
    (:attr:`pieces`), and works out the competent copies (:attr:`copies`) from them. That
    is a cache of what the GIG gives: see :func:`element_pieces` and
    :func:`competent_copies`.

    :param int element_length: The length of the element
    :param list copies: The starts of the copies in the founders (on chromosome 0, each
        forwards), which must not overlap
    :param float transposition_rate: The probability that a competent copy makes a new copy
        in each meiosis
    :param float mutation_rate: The rate of mutations per unmutated position per meiosis
    :param float silencing_rate: The probability that a competent copy is silenced in each
        meiosis (default 0)
    :param float excision_rate: The probability that a competent copy is excised in each
        meiosis (default 0): left out of the child's genome, with nothing left in its place
    :param fitness: An optional function ``fitness(copies, length)`` of the number of
        competent copies of an individual and of its genome length (each summed over its two
        genomes), giving its fitness: each parent is then chosen with probability
        proportional to its fitness (viability selection). The length stands in for the
        total number of copies, dead or alive (the length of each current genome is
        ``sim.genome_lengths``), e.g. for selection against all insertions, as in the classic
        theory. By default, all individuals have the same chance
    :param str family: The name of the family (default ``"TE"``)
    :param int min_chain_length: The shortest chain of homology in which a crossover can
        be placed (if longer than ``element_length``, crossovers can't join different copies)
    :param int max_gap: The largest gap between consecutive blocks of a chain
    :param bool sample_crossovers: As for the base class (default True)
    :param bool require_crossover: As for the base class (default False)
    :param int simplify_interval: If given, simplify the tables every this many
        generations, with a horizon at the founders (see
        :class:`~giglib.tools.simulation.dtwf.DTWF_simulator`), and fully at the end. The
        cache is kept, with its node IDs updated, as simplification makes no difference to
        it
    :param int full_simplify_interval: If given, simplify the tables fully every this
        many generations (and at the end)
    """

    @property
    def pieces(self):
        """
        The unmutated pieces of the element in each genome of the current generation, as a
        dict mapping each genome to a list of ``(left, length, offset, sign)`` tuples in
        order along it (the cache: see :func:`whole_copies` for what the tuples mean, and
        :func:`element_pieces` for the same thing worked out from the GIG). A silenced
        activity site is left out, like a mutated position.
        """
        return {u: list(pieces) for u, pieces in self._cache.items()}

    @property
    def copies(self):
        """
        The competent copies of each genome of the current generation, as a dict mapping
        each genome to a list of ``(start, reversed)`` tuples in order along it, worked out
        from :attr:`pieces` (see :func:`competent_copies`)
        """
        return {u: _copies_from_pieces(pieces, self.element_length) for u, pieces in self._cache.items()}

    def _founder_cache(self):
        return [(start, self.element_length, 0, 1) for start in self._founder_copies]

    def plan_inheritance(self, parent_nodes, _, rng):
        """
        Plan a child genome: its unmutated pieces of the element, its iedges (from a
        crossover between the two parent genomes, and any transpositions), and its
        mutations and marks
        """
        *_, segments = self.crossover_segments(parent_nodes, rng)
        length = self.element_length
        self._transpose(segments, _copies_from_pieces(inherited_pieces(segments, self._cache), length), rng)
        # Mutation: each unmutated position of the element can be hit, and is then no part
        # of any competent copy, now or later
        pieces = inherited_pieces(segments, self._cache)
        unmutated = sum(piece[1] for piece in pieces)
        num_mutations = rng.binomial(unmutated, 1 - math.exp(-self.mutation_rate))
        positions = sorted(_position_of(pieces, int(i)) for i in rng.choice(unmutated, num_mutations, replace=False))
        mutations = [(position, str(rng.choice(list("ACGT"))), 0) for position in positions]
        pieces = remove_positions(pieces, positions)
        # Silencing: a silenced activity site is left out of the pieces, as if mutated
        if self.silencing_rate > 0:
            sites = [
                activity_site(start, is_reversed, length)
                for start, is_reversed in _copies_from_pieces(pieces, length)
                if rng.random() < self.silencing_rate
            ]
            mutations += [(site, "", _MARK_FLAGS) for site in sites]
            pieces = remove_positions(pieces, sorted(sites))
        return pieces, segment_iedges(segments), mutations


class DTWF_TE_mark_sim(_DTWF_TE_base):
    """
    A faster alternative to :class:`DTWF_TE_sim`, with the same parameters, in which a copy
    that dies stays dead ("once dead, always dead": dead copies aren't resurrectable), and
    each death is recorded in the GIG as a mark at the copy's activity site (its first base).

    A copy is *competent* (able to transpose) if it is a whole copy of the element, in one
    orientation, every piece of which descends from a competent copy in a parent, and which
    isn't mutated or silenced. So a copy that is mutated, silenced, or broken by an
    insertion or by a crossover with part of a dead copy dies, and no piece of it makes a
    competent copy again, while a crossover between two competent copies at the same place
    leaves a competent copy. In each meiosis, after the crossover:

    - **Death by breaking:** wherever the child inherits the activity site of a parent's
      competent copy, but the copy isn't whole any more, the activity site is marked, on
      the child (with flags :data:`~giglib.MUTATION_IS_MARK` and :data:`TE_MARK`).
    - **Transposition:** each competent copy makes a new copy of itself with probability
      ``transposition_rate``, and is excised with probability ``excision_rate``, as for
      :class:`DTWF_TE_sim`.
    - **Mutation:** each competent copy is mutated with probability ``1 - exp(-mutation_rate
      * element_length)``, at a random position in it, recorded in the GIG (with a random
      derived state), and its activity site is marked. Mutations elsewhere don't affect the
      ancestry, so aren't simulated.
    - **Silencing:** each competent copy that isn't mutated is silenced with probability
      ``silencing_rate``, and its activity site is marked.

    So a copy is competent exactly when its activity site has no mark on its path back to
    the node of origin. The simulator keeps only the competent copies of each genome of the
    current generation (:attr:`copies`), each a whole element, as a cache of what the GIG
    gives (see :func:`unmarked_copies`).

    The parameters are as for :class:`DTWF_TE_sim`.
    """

    @property
    def copies(self):
        """
        The competent copies of each genome of the current generation, as a dict mapping
        each genome to a list of ``(start, reversed)`` tuples in order along it (the cache:
        see :func:`unmarked_copies` for the same thing worked out from the GIG)
        """
        return {u: list(copies) for u, copies in self._cache.items()}

    def _founder_cache(self):
        return [(start, False) for start in self._founder_copies]

    def plan_inheritance(self, parent_nodes, _, rng):
        """
        Plan a child genome: its competent copies, its iedges (from a crossover between the
        two parent genomes, and any transpositions), and its mutations and marks
        """
        *_, segments = self.crossover_segments(parent_nodes, rng)
        length = self.element_length
        competent = {parent: _pieces_of_copies(self._cache[parent], length) for parent in parent_nodes}
        self._transpose(segments, _copies_from_pieces(inherited_pieces(segments, competent), length), rng)
        # The pieces of the parents' competent copies that the child inherits, and the
        # activity sites among them: those not of a whole copy any more are marked
        pieces = inherited_pieces(segments, competent)
        whole = _copies_from_pieces(pieces, length)
        whole_sites = {activity_site(start, is_reversed, length) for start, is_reversed in whole}
        mutations = [(site, "", _MARK_FLAGS) for site in _activity_sites(pieces) if site not in whole_sites]
        copies = []
        p_mutation = 1 - math.exp(-self.mutation_rate * length)
        for start, is_reversed in whole:
            if rng.random() < p_mutation:
                position = start + int(rng.integers(length))
                mutations.append((position, str(rng.choice(list("ACGT"))), 0))
            elif not (self.silencing_rate > 0 and rng.random() < self.silencing_rate):
                copies.append((start, is_reversed))
                continue
            mutations.append((activity_site(start, is_reversed, length), "", _MARK_FLAGS))
        return copies, segment_iedges(segments), mutations


def activity_site(start, is_reversed, element_length):
    """
    The activity site of a whole copy of an element (the position of its first base): its
    ``start`` if it is forwards, or its last position if it is reversed
    """
    return start + element_length - 1 if is_reversed else start


def inherited_pieces(segments, pieces_by_parent):
    """
    The pieces of the element (see :func:`whole_copies`) in a genome made of ``segments``:
    the parents' pieces in ``pieces_by_parent`` (a dict mapping each parent to its pieces),
    in the child's coordinates, in order along the child's genome
    """
    pieces = []
    lefts = {}  # the lefts of each parent's pieces, which are in order and don't overlap
    child_start = 0
    for parent, parent_start, segment_length, segment_reversed in segments:
        parent_end = parent_start + segment_length
        parent_pieces = pieces_by_parent[parent]
        if parent not in lefts:
            lefts[parent] = [piece[0] for piece in parent_pieces]
        # Only the pieces that can overlap the segment: from the last that starts at or
        # before its start (found by bisection), to the last that starts before its end
        for i in range(max(bisect.bisect_right(lefts[parent], parent_start) - 1, 0), len(parent_pieces)):
            piece_left, piece_length, offset, sign = parent_pieces[i]
            if piece_left >= parent_end:
                break
            lo, hi = max(parent_start, piece_left), min(parent_end, piece_left + piece_length)
            if lo >= hi:
                continue
            # The leftmost of the child's positions is the parent's position hi - 1 if
            # the segment is reversed, and lo otherwise
            if segment_reversed:
                left, from_position = child_start + parent_end - hi, hi - 1
            else:
                left, from_position = child_start + lo - parent_start, lo
            pieces.append(
                (left, hi - lo, offset + sign * (from_position - piece_left), -sign if segment_reversed else sign)
            )
        child_start += segment_length
    return merge_pieces(pieces)


def whole_copies(pieces, element_length):
    """
    The whole copies of an element made of ``pieces``, each a ``(left, length, offset,
    sign)`` tuple: a stretch of a genome from ``left``, whose leftmost position is position
    ``offset`` of the element, with the element's positions running in the same direction
    (``sign`` 1) or the opposite one (-1). A whole copy is made of pieces that follow each
    other along the genome and through the element in one direction, covering it all.
    Returns a list of ``(start, reversed, indexes)`` tuples, with the indexes of the pieces
    of each copy, in order along the genome.
    """
    copies = []
    run = []  # the indexes of the pieces that continue each other, so far
    order = sorted(range(len(pieces)), key=lambda k: pieces[k][0])

    def finish(run):
        left, _, offset, sign = pieces[run[0]]
        covered = sum(pieces[k][1] for k in run)
        first_offset = 0 if sign > 0 else element_length - 1
        if covered == element_length and offset == first_offset:
            copies.append((left, sign < 0, list(run)))

    for k in order:
        left, n, offset, sign = pieces[k]
        if run:
            last_left, last_n, last_offset, last_sign = pieces[run[-1]]
            if left == last_left + last_n and sign == last_sign and offset == last_offset + sign * last_n:
                run.append(k)
                continue
            finish(run)
        run = [k]
    if run:
        finish(run)
    return copies


def merge_pieces(pieces):
    """
    The pieces (see :func:`whole_copies`) in order along the genome, with those that follow
    each other along the genome and through the element joined into one
    """
    merged = []
    for left, length, offset, sign in sorted(pieces):
        if merged:
            last_left, last_length, last_offset, last_sign = merged[-1]
            if left == last_left + last_length and sign == last_sign and offset == last_offset + sign * last_length:
                merged[-1] = (last_left, last_length + length, last_offset, last_sign)
                continue
        merged.append((left, length, offset, sign))
    return merged


def remove_positions(pieces, positions):
    """
    The pieces (see :func:`whole_copies`, in order along the genome) with the given
    positions of the genome taken out of them, splitting a piece in two where a position
    removed is in the middle of it

    :param list positions: The positions to remove, in increasing order
    """
    kept = []
    i = 0
    for left, length, offset, sign in pieces:
        while i < len(positions) and positions[i] < left:
            i += 1
        start = left
        while i < len(positions) and positions[i] < left + length:
            if positions[i] > start:
                kept.append((start, positions[i] - start, offset + sign * (start - left), sign))
            start = positions[i] + 1
            i += 1
        if start < left + length:
            kept.append((start, left + length - start, offset + sign * (start - left), sign))
    return kept


def element_pieces(gig, nodes=None, *, family=None):
    """
    The unmutated pieces of an element in the genomes of a GIG, found from the GIG alone,
    as the cache of :class:`DTWF_TE_sim` holds them (:attr:`~DTWF_TE_sim.pieces`). The
    element is the one recorded by its node of origin, as an anchored feature under
    ``"transposable_elements"`` (:func:`giglib.tools.annotations.anchored`), and its pieces
    are found by tracing it down (:func:`giglib.tools.annotations.descent`), leaving out
    each position from the genome where it is mutated or marked with :data:`TE_MARK` (below
    the node of origin, whose own mutations give the ancestral states of the element; other
    marks, which change no base, are ignored). The rule depends only on what happened to
    each position, which is what simplification keeps (where a position came from, and the
    mutations on its path), so simplifying first makes no difference to the pieces of the
    genomes that are left.

    :param giglib.Graph gig: The GIG
    :param list nodes: The genomes whose pieces to return (default: all those with any)
    :param str family: The family of the element (default: the only one the GIG records)
    :return: For each genome, its unmutated pieces of the element, as a list of
        ``(left, length, offset, sign)`` tuples in order along it (see
        :func:`whole_copies`), on chromosome 0
    :rtype: dict(int, list(tuple(int, int, int, int)))
    :raises ValueError: If the GIG records elements, but not exactly one of the family, or any
        of it descends onto a chromosome other than 0 in the genomes returned, as the
        simulators only use one chromosome (see :issue:`421`)
    """
    element = _element(gig, family)
    if element is None:  # every copy is lost
        return _for_nodes({}, nodes)

    def keep(node, pieces):
        # The node of origin's own mutations give the element's ancestral states, and marks
        # of other programs change no base, so neither breaks a copy
        if node == element.node:
            return pieces
        kept = []
        for index, descent in pieces:
            chromosome = descent.segment.chromosome
            mutations = _mutations_on(gig, node, chromosome)
            removed = sorted(m.position for m in mutations if not m.is_mark() or m.flags & TE_MARK)
            for left, length, _, _ in remove_positions([_piece(descent)], removed):
                kept.append((index, Descent(Segment(left, left + length, chromosome), descent.to_node)))
        return kept

    descents = annotations.descent(gig, [element], nodes=nodes, keep=keep)
    annotations.require_chromosome_0(descents)
    found = {u: merge_pieces([_piece(d) for d in found]) for u, (found,) in descents.items()}
    return _for_nodes(found, nodes)


def _piece(descent):
    """
    A part of the element in a genome, as a ``(left, length, offset, sign)`` piece (see
    :func:`whole_copies`)
    """
    segment, to_node = descent
    return (segment.left, segment.right - segment.left, to_node.inverse().position(segment.left), to_node.sign)


def competent_copies(gig, nodes=None, *, family=None):
    """
    The competent copies of an element in the genomes of a GIG, found from the GIG alone,
    by the rule of :class:`DTWF_TE_sim`: whole copies of the element, none of whose
    positions has a mutation on its path back to its node of origin, nor its activity site
    a mark of silencing. They are the whole copies (:func:`whole_copies`) made of the pieces
    that :func:`element_pieces` finds, so simplifying first makes no difference to them
    either.

    :param giglib.Graph gig: The GIG
    :param list nodes: The genomes whose copies to return (default: all those with any)
    :param str family: The family of the element (default: the only one the GIG records)
    :return: For each genome, its competent copies, as a list of ``(start, reversed)``
        tuples in order along it (on chromosome 0)
    :rtype: dict(int, list(tuple(int, bool)))
    """
    element = _element(gig, family)
    if element is None:  # every copy is lost
        return _for_nodes({}, nodes)
    element_length = element.right - element.left
    pieces = element_pieces(gig, nodes, family=family)
    found = {u: _copies_from_pieces(p, element_length) for u, p in pieces.items()}
    return _for_nodes(found, nodes)


def unmarked_copies(gig, nodes=None, *, family=None):
    """
    The competent copies of an element in the genomes of a GIG, found from the GIG alone,
    by the rule of :class:`DTWF_TE_mark_sim`: those whose activity site has no mark with
    :data:`TE_MARK` on its path back to the element's node of origin (other marks, and
    mutations, are ignored). They are found by tracing only the activity site (position 0
    of the element) down (:func:`giglib.tools.annotations.descent`), stopping at marks, so
    the cost grows with the competent copies, not with all the element's material.
    Simplification moves marks down, or removes them where no sample inherits them, so
    simplifying first makes no difference to the copies of the genomes that are left.

    :param giglib.Graph gig: The GIG
    :param list nodes: The genomes whose copies to return (default: all those with any)
    :param str family: The family of the element (default: the only one the GIG records)
    :return: For each genome, its competent copies, as a list of ``(start, reversed)``
        tuples in order along it (on chromosome 0)
    :rtype: dict(int, list(tuple(int, bool)))
    :raises ValueError: If the GIG records elements, but not exactly one of the family, or any
        activity site descends onto a chromosome other than 0 in the genomes returned, as
        the simulators only use one chromosome (see :issue:`421`)
    """
    element = _element(gig, family)
    if element is None:  # every copy is lost
        return _for_nodes({}, nodes)
    element_length = element.right - element.left
    site = element._replace(right=element.left + 1)

    def keep(node, pieces):
        kept = []
        for index, d in pieces:
            mutations = _mutations_on(gig, node, d.segment.chromosome)
            if not any(m.position == d.segment.left and m.is_mark() and m.flags & TE_MARK for m in mutations):
                kept.append((index, d))
        return kept

    found = {}
    sites = annotations.descent(gig, [site], nodes=nodes, keep=keep)
    annotations.require_chromosome_0(sites)
    for u, (descents,) in sites.items():
        copies = []
        for d in descents:
            is_reversed = d.to_node.sign < 0
            copies.append((d.segment.left - element_length + 1 if is_reversed else d.segment.left, is_reversed))
        found[u] = sorted(copies)
    return _for_nodes(found, nodes)


def _element(gig, family):
    """
    The element recorded by the node of origin of ``family`` (or of the only family the GIG
    records), as an :class:`~giglib.tools.annotations.Anchor`, or None if the GIG records
    no element at all (as once every copy is lost, simplifying fully removes the node of
    origin). If it records elements, but none of ``family``, that is an error, as the name
    is probably wrong. (So if one of several families loses every copy, its name is no
    longer recognised)
    """
    elements = annotations.anchored(gig, "transposable_elements", required=False)
    if not elements:
        return None
    if family is not None:
        elements = [e for e in elements if e.info["family"] == family]
    if len(elements) != 1:
        which = "any family" if family is None else f"family {family!r}"
        raise ValueError(f"The GIG records {len(elements)} elements of {which}: expected one")
    if elements[0].left != 0:
        # (the element is positions 0 to its length of the node of origin's genome)
        raise ValueError("The element recorded by a node of origin must start at position 0")
    return elements[0]


def _mutations_on(gig, node, chromosome):
    """
    The mutations of a node on a chromosome
    """
    return gig.mutations_for_node(node, chromosome=chromosome)


def _for_nodes(found, nodes):
    """
    The entries of ``found`` for each of ``nodes`` (empty for those not found), or if
    ``nodes`` is None, those that aren't empty
    """
    if nodes is None:
        return {u: value for u, value in found.items() if value}
    return {u: found.get(u, []) for u in nodes}


def _pieces_of_copies(copies, element_length):
    """
    Whole copies, given as ``(start, reversed)``, as pieces (see :func:`whole_copies`)
    """
    return [
        (start, element_length, element_length - 1, -1) if is_reversed else (start, element_length, 0, 1)
        for start, is_reversed in copies
    ]


def _activity_sites(pieces):
    """
    The positions in the genome of position 0 of the element, in any of ``pieces``
    """
    sites = []
    for left, length, offset, sign in pieces:
        step = -offset * sign  # from the leftmost position to position 0 of the element
        if 0 <= step < length:
            sites.append(left + step)
    return sites


def _copies_from_pieces(pieces, element_length):
    """
    The ``(start, reversed)`` of each whole copy made of ``pieces``, in order along the
    genome
    """
    return [(start, is_reversed) for start, is_reversed, _ in whole_copies(pieces, element_length)]


def _position_of(pieces, i):
    """
    The position in the genome of the ``i``th unmutated position of the element, counting
    along ``pieces`` in order
    """
    for left, length, _, _ in pieces:
        if i < length:
            return left + i
        i -= length
    raise ValueError(f"The pieces hold fewer than {i + 1} positions")
