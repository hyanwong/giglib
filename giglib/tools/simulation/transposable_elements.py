"""
A forward-time simulator of a family of transposable elements (TEs), whose copies can copy
themselves to new places in the genome (copy-and-paste transposition), and the helpers that
work out from a GIG which copies can still do so (see :ref:`sec_design_simulators_tes`).
"""

import math

import numpy as np

from ...graph import Descent
from ...tables import Segment
from .crossovers import DTWF_crossover_sim, copy_segments, segment_iedges, split_segments


class DTWF_TE_sim(DTWF_crossover_sim):
    """
    A DTWF simulator with one crossover per meiosis (see
    :class:`~giglib.tools.simulation.crossovers.DTWF_crossover_sim`), and copies of one
    family of transposable elements, each ``element_length`` positions long.

    The family has a node of its own (its *node of origin*, ``origin_node``, at time
    +inf, whose metadata names the family), whose genome is the family's element. Each copy
    in the founders inherits the whole element from it, and the rest of their genomes from
    the default homology root, so all copies are homologous through the node of origin.

    A copy is *competent* (able to transpose) if it is a whole copy of the element, in one
    orientation, and **none of its positions has a mutation on its path back to the node of
    origin**. So a copy that is mutated, or broken by an insertion or by a crossover with
    part of another copy, can become whole and unmutated again through a later crossover
    ("repair by recombination"): the rule is about the history of each position, not of the
    copy as a whole. In each meiosis, after the crossover:

    - **Transposition:** each competent copy makes a new copy of itself with probability
      ``transposition_rate``, inserted at a random place in the child's genome (which can be
      inside another copy, breaking it), in a random orientation.
    - **Mutation:** each unmutated position of the element is hit with probability
      ``1 - exp(-mutation_rate)``, and the mutation is recorded in the GIG, with a random
      derived state. A mutation at a position that is mutated already would change nothing,
      so those aren't simulated.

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
    :param str family: The name of the family (default ``"TE"``)
    :param int min_chain_length: The shortest chain of homology in which a crossover can
        be placed (if longer than ``element_length``, crossovers can't join different copies)
    :param int max_gap: The largest gap between consecutive blocks of a chain
    :param bool sample_crossovers: As for the base class (default True)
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
        family="TE",
        sample_crossovers=True,
        skip_validate=False,
        initial_sizes=None,
    ):
        super().__init__(
            min_chain_length=min_chain_length,
            max_gap=max_gap,
            sample_crossovers=sample_crossovers,
            skip_validate=skip_validate,
            initial_sizes=initial_sizes,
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
        self.transposition_rate = transposition_rate
        self.mutation_rate = mutation_rate
        self.family = family
        self.origin_node = None
        self._pieces = {}  # for each current genome, its unmutated pieces (see pieces)

    @property
    def pieces(self):
        """
        The unmutated pieces of the element in each genome of the current generation, as a
        dict mapping each genome to a list of ``(left, length, offset, sign)`` tuples in
        order along it (the cache: see :func:`whole_copies` for what the tuples mean, and
        :func:`element_pieces` for the same thing worked out from the GIG)
        """
        return {u: list(pieces) for u, pieces in self._pieces.items()}

    @property
    def copies(self):
        """
        The competent copies of each genome of the current generation, as a dict mapping
        each genome to a list of ``(start, reversed)`` tuples in order along it, worked out
        from :attr:`pieces` (see :func:`competent_copies`)
        """
        return {u: _copies_from_pieces(pieces, self.element_length) for u, pieces in self._pieces.items()}

    def initialise_population(self, time, size, seq_lens, node_flags=None):
        self.origin_node = None  # (made when the first founder's iedges are added)
        pop = super().initialise_population(time, size, seq_lens, node_flags)
        if self._founder_copies[-1] + self.element_length > seq_lens[0]:
            raise ValueError("Copies must be within the sequence")
        founder_pieces = [(start, self.element_length, 0, 1) for start in self._founder_copies]
        self._pieces = {u: founder_pieces for nodes in pop.values() for u in nodes}
        return pop

    def add_founder_iedges(self, u, chromosome, length):
        """
        The founders inherit their copies from the node of origin, and the rest of their
        genome from the default homology root
        """
        if self.origin_node is None:
            # The tables have just been cleared, and the default homology root made
            self.origin_node = self.tables.nodes.add_row(time=np.inf, metadata={"family": self.family})
        pieces = []  # (parent, child_left, child_right, parent_left)
        left = 0
        for start in self._founder_copies:
            pieces.append((self.default_homology_root, left, start, left))
            pieces.append((self.origin_node, start, start + self.element_length, 0))
            left = start + self.element_length
        pieces.append((self.default_homology_root, left, length, left))
        for parent, child_left, child_right, parent_left in pieces:
            if child_right > child_left:
                self.add_iedge_row(
                    u,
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
        # Keep only the pieces of the new generation: the parents' are no longer needed
        self._pieces = {u: self._pieces[u] for nodes in self.pop.values() for u in nodes}

    def _remap_nodes(self, node_map, current):
        super()._remap_nodes(node_map, current)
        self.origin_node = int(node_map[self.origin_node])
        self._pieces = {int(node_map[u]): self._pieces[u] for u in current}

    def plan_inheritance(self, parent_nodes, _, rng):
        """
        Plan a child genome: its unmutated pieces of the element, its iedges (from a
        crossover between the two parent genomes, and any transpositions), and the
        positions of its mutations
        """
        *_, segments = self.crossover_segments(parent_nodes, rng)
        length = self.element_length
        # Transposition: copy each chosen competent copy (as segments of the parents), then
        # insert the copies at random places, one after another
        new_copies = [
            copy_segments(segments, start, start + length, reverse=rng.random() < 0.5)
            for start, _ in _copies_from_pieces(self._child_pieces(segments), length)
            if rng.random() < self.transposition_rate
        ]
        for new_copy in new_copies:
            genome_length = sum(segment[2] for segment in segments)
            i = split_segments(segments, int(rng.integers(genome_length + 1)))
            segments[i:i] = new_copy
        # Mutation: each unmutated position of the element can be hit, and is then no part
        # of any competent copy, now or later
        pieces = self._child_pieces(segments)
        unmutated = sum(piece[1] for piece in pieces)
        num_mutations = rng.binomial(unmutated, 1 - math.exp(-self.mutation_rate))
        positions = sorted(_position_of(pieces, int(i)) for i in rng.choice(unmutated, num_mutations, replace=False))
        mutations = [(position, str(rng.choice(list("ACGT")))) for position in positions]
        return remove_positions(pieces, positions), segment_iedges(segments), mutations

    def add_inheritance(self, child, plan):
        pieces, iedges, mutations = plan
        self._pieces[child] = pieces
        super().add_inheritance(child, iedges)
        for position, derived_state in mutations:
            self.tables.mutations.add_row(child, position, derived_state)

    def _child_pieces(self, segments):
        """
        The unmutated pieces of the element in a genome made of ``segments``, before any
        mutations of its own: the parents' pieces, in the child's coordinates
        """
        pieces = []
        child_start = 0
        for parent, parent_start, segment_length, segment_reversed in segments:
            parent_end = parent_start + segment_length
            for piece_left, piece_length, offset, sign in self._pieces[parent]:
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


def element_pieces(gig, origin_node, element_length, nodes=None):
    """
    The unmutated pieces of an element in the genomes of a GIG, found from the GIG alone,
    as the cache of :class:`DTWF_TE_sim` holds them (:attr:`~DTWF_TE_sim.pieces`). They are
    found by tracing the element down from ``origin_node``
    (:meth:`giglib.Graph.trace_down`), leaving out each position from the genome where it
    is mutated (below the node of origin, whose own mutations give the ancestral states of the
    element; marks, which change no base, are ignored). The rule depends only on what
    happened to each position, which is what simplification keeps (where a position came
    from, and the mutations on its path), so simplifying first makes no difference to the
    pieces of the genomes that are left.

    :param giglib.Graph gig: The GIG
    :param int origin_node: The node whose genome is the element
    :param int element_length: The length of the element
    :param list nodes: The genomes whose pieces to return (default: all those reached)
    :return: For each genome, its unmutated pieces of the element, as a list of
        ``(left, length, offset, sign)`` tuples in order along it (see
        :func:`whole_copies`), on chromosome 0
    :rtype: dict(int, list(tuple(int, int, int, int)))
    :raises ValueError: If any of the element descends onto a chromosome other than 0, as
        the simulator only uses one chromosome
    """
    found = {}

    def keep(node, descents):
        # The node of origin's own mutations give the element's ancestral states, and marks
        # change no base, so neither breaks a copy
        mutated = []
        if node != origin_node:
            mutated = sorted(m.position for m in gig.mutations_for_node(node, chromosome=0) if not m.is_mark())
        pieces, kept = [], []
        for segment, to_node in descents:
            if segment.chromosome != 0:
                raise ValueError(
                    f"Part of the element descends onto chromosome {segment.chromosome} of node {node}: "
                    "only copies on chromosome 0 are supported"
                )
            piece = (segment.left, segment.right - segment.left, to_node.inverse().position(segment.left), to_node.sign)
            for left, length, offset, sign in remove_positions([piece], mutated):
                pieces.append((left, length, offset, sign))
                kept.append(Descent(Segment(left, left + length, 0), to_node))
        found[node] = merge_pieces(pieces)
        return kept

    gig.trace_down(origin_node, chromosome=0, left=0, right=element_length, keep=keep)
    if nodes is None:
        return {u: pieces for u, pieces in found.items() if pieces}
    return {u: found.get(u, []) for u in nodes}


def competent_copies(gig, origin_node, element_length, nodes=None):
    """
    The competent copies of an element in the genomes of a GIG, found from the GIG alone,
    by the rule of :class:`DTWF_TE_sim`: whole copies of the element of ``origin_node``,
    none of whose positions has a mutation on its path back to it. They are the whole
    copies (:func:`whole_copies`) made of the pieces that :func:`element_pieces` finds, so
    simplifying first makes no difference to them either.

    :param giglib.Graph gig: The GIG
    :param int origin_node: The node whose genome is the element
    :param int element_length: The length of the element
    :param list nodes: The genomes whose copies to return (default: all those with any)
    :return: For each genome, its competent copies, as a list of ``(start, reversed)``
        tuples in order along it (on chromosome 0)
    :rtype: dict(int, list(tuple(int, bool)))
    """
    found = {
        u: _copies_from_pieces(pieces, element_length)
        for u, pieces in element_pieces(gig, origin_node, element_length, nodes).items()
    }
    if nodes is None:
        return {u: copies for u, copies in found.items() if copies}
    return found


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
