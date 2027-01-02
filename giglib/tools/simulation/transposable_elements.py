"""
Finding the copies of a family of transposable elements in a GIG alone, by the rules of the
simulators in :mod:`~giglib.tools.simulation.transposable_elements_forward` (see
:ref:`sec_design_simulators_tes`), so that their caches can be checked, or rebuilt after
simplification; and the *pieces* of an element (stretches of a genome, each mapped to the
element) that both they and the simulators work with.
"""

import numpy as np

from ...graph import Descent
from ...tables import Segment
from .. import annotations

#: The mutation flag of a mark made by the simulators in
#: :mod:`~giglib.tools.simulation.transposable_elements_forward` (see :ref:`sec_tools`), set as well
#: as :data:`~giglib.MUTATION_IS_MARK`, at the activity site of a copy that is silenced, or (in
#: :class:`~.DTWF_TE_mark_sim`) that is no longer competent
TE_MARK = np.uint32(1 << 16)

#: The ID of the chromosome that holds each genome's *pool*: its unlinked copies, laid end to
#: end, each whole and forwards in the simulators of
#: :mod:`~giglib.tools.simulation.transposable_elements_forward` (see
#: :ref:`sec_design_simulators_te_unlinked`). It is only a
#: container, not a real chromosome: a position in it says which copy, not where the copy is
POOL = 1


def activity_site(start, is_reversed, element_length):
    """
    The activity site of a whole copy of an element (the position of its first base): its
    ``start`` if it is forwards, or its last position if it is reversed
    """
    return start + element_length - 1 if is_reversed else start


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


def copies_from_pieces(pieces, element_length):
    """
    The ``(start, reversed)`` of each whole copy made of ``pieces``, in order along the
    genome
    """
    return [(start, is_reversed) for start, is_reversed, _ in whole_copies(pieces, element_length)]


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


def element_pieces(gig, nodes=None, *, family=None, chromosome=0):
    """
    The unmutated pieces of an element in the genomes of a GIG, found from the GIG alone,
    as the cache of :class:`~.DTWF_TE_sim` holds them (:attr:`~.DTWF_TE_sim.pieces`). The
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
    :param int chromosome: The chromosome whose pieces to return (default 0, the focal
        chromosome; :data:`POOL` for the pool)
    :return: For each genome, its unmutated pieces of the element on ``chromosome``, as a
        list of ``(left, length, offset, sign)`` tuples in order along it (see
        :func:`whole_copies`)
    :rtype: dict(int, list(tuple(int, int, int, int)))
    :raises ValueError: If the GIG records elements, but not exactly one of the family
    """
    element = recorded_element(gig, family)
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
    found = {
        u: merge_pieces([_piece(d) for d in found if d.segment.chromosome == chromosome])
        for u, (found,) in descents.items()
    }
    return _for_nodes(found, nodes)


def _piece(descent):
    """
    A part of the element in a genome, as a ``(left, length, offset, sign)`` piece (see
    :func:`whole_copies`)
    """
    segment, to_node = descent
    return (segment.left, segment.right - segment.left, to_node.inverse().position(segment.left), to_node.sign)


def competent_copies(gig, nodes=None, *, family=None, chromosome=0):
    """
    The competent copies of an element in the genomes of a GIG, found from the GIG alone,
    by the rule of :class:`~.DTWF_TE_sim`: whole copies of the element, none of whose
    positions has a mutation on its path back to its node of origin, nor its activity site
    a mark of silencing. They are the whole copies (:func:`whole_copies`) made of the pieces
    that :func:`element_pieces` finds, so simplifying first makes no difference to them
    either.

    :param giglib.Graph gig: The GIG
    :param list nodes: The genomes whose copies to return (default: all those with any)
    :param str family: The family of the element (default: the only one the GIG records)
    :param int chromosome: The chromosome whose copies to return (default 0, the focal
        chromosome; :data:`POOL` for the pool)
    :return: For each genome, its competent copies on ``chromosome``, as a list of
        ``(start, reversed)`` tuples in order along it
    :rtype: dict(int, list(tuple(int, bool)))
    """
    element = recorded_element(gig, family)
    if element is None:  # every copy is lost
        return _for_nodes({}, nodes)
    element_length = element.right - element.left
    pieces = element_pieces(gig, nodes, family=family, chromosome=chromosome)
    found = {u: copies_from_pieces(p, element_length) for u, p in pieces.items()}
    return _for_nodes(found, nodes)


def unmarked_copies(gig, nodes=None, *, family=None, chromosome=0):
    """
    The competent copies of an element in the genomes of a GIG, found from the GIG alone,
    by the rule of :class:`~.DTWF_TE_mark_sim`: those whose activity site has no mark with
    :data:`TE_MARK` on its path back to the element's node of origin (other marks, and
    mutations, are ignored). They are found by tracing only the activity site (position 0
    of the element) down (:func:`giglib.tools.annotations.descent`), stopping at marks, so
    the cost grows with the competent copies, not with all the element's material.
    Simplification moves marks down, or removes them where no sample inherits them, so
    simplifying first makes no difference to the copies of the genomes that are left.

    :param giglib.Graph gig: The GIG
    :param list nodes: The genomes whose copies to return (default: all those with any)
    :param str family: The family of the element (default: the only one the GIG records)
    :param int chromosome: The chromosome whose copies to return (default 0, the focal
        chromosome; :data:`POOL` for the pool)
    :return: For each genome, its competent copies on ``chromosome``, as a list of
        ``(start, reversed)`` tuples in order along it
    :rtype: dict(int, list(tuple(int, bool)))
    :raises ValueError: If the GIG records elements, but not exactly one of the family
    """
    element = recorded_element(gig, family)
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
    for u, (descents,) in sites.items():
        copies = []
        for d in descents:
            if d.segment.chromosome != chromosome:
                continue
            is_reversed = d.to_node.sign < 0
            copies.append((d.segment.left - element_length + 1 if is_reversed else d.segment.left, is_reversed))
        found[u] = sorted(copies)
    return _for_nodes(found, nodes)


def recorded_element(gig, family=None):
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
