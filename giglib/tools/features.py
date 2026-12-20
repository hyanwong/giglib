"""
Features of genomes found from their homology: regions homologous to part of another genome
(:func:`homologous_intervals`), where a genome's homology with another is reversed or missing
(:func:`compared_with`), and the parts of a genome descended from each founder
(:func:`painted`). Each is given as the starts and ends of intervals, in the form taken by
:func:`giglib.tools.viz.plot_genome`.
"""

import numpy as np

from giglib import intervals


def homologous_intervals(gig, u, other, left, right, *, chromosome=0, other_chromosome=0, mode="first_mrca"):
    """
    The intervals of genome ``u`` that are homologous to the positions from ``left`` to
    ``right`` of another genome, ``other``, as features for :func:`giglib.tools.viz.plot_genome`, each running
    from the end homologous to ``left`` to the end homologous to ``right``: so an interval that
    is reversed relative to ``other`` (e.g. through an inversion) runs backwards, its end
    before its start. E.g. with an ancestor as ``other``, this finds the same region in each
    of its descendants, and its direction there.

    :param giglib.Graph gig: The GIG
    :param int u: The genome whose intervals these are (in its coordinates)
    :param int other: The genome whose positions they are homologous to
    :param int left: The first position of ``other``
    :param int right: The position of ``other`` after the last
    :param int chromosome: The chromosome of ``u`` (default 0)
    :param int other_chromosome: The chromosome of ``other`` (default 0)
    :param str mode: The ``mode`` of :meth:`~giglib.Graph.find_homology` (default
        ``"first_mrca"``)
    :return: The starts and ends of the intervals, as arrays
    :rtype: tuple
    """
    if u == other and chromosome == other_chromosome:
        # Each position is homologous to itself (find_homology leaves out this trivial homology)
        lo, hi = max(left, 0), min(right, gig.sequence_length(u, chromosome=chromosome))
        return _as_arrays([(lo, hi)] if lo < hi else [])
    homology = gig.find_homology(u, other, mode=mode, u_chromosome=chromosome, v_chromosome=other_chromosome)
    return intervals_from_homology(homology, [(left, right)])


def intervals_from_homology(homology, regions):
    """
    The intervals of a genome ``u`` that are homologous to some regions of another genome,
    as for :func:`homologous_intervals`, but from the records of homology between them
    (from :meth:`~giglib.Graph.find_homology` with ``u`` first), so that several regions can
    be mapped with one search.

    :param list homology: The :class:`~giglib.Homology` records between ``u`` and the other
        genome
    :param list regions: The ``(left, right)`` regions of the other genome
    :return: The starts and ends of the intervals, as arrays
    :rtype: tuple
    """
    regions = intervals.normalise(regions)
    starts, ends = [], []
    for h in homology:
        v_left, v_right = min(h.v.left, h.v.right), max(h.v.left, h.v.right)
        # Only the regions that overlap h, found by bisection
        for left, right in intervals.overlapping(regions, v_left, v_right):
            # The part of h in [left, right) of the other genome, mapped back to u
            lo, hi = max(left, v_left), min(right, v_right)
            a, b = sorted(h.map.inverse().interval(lo, hi))
            starts.append(b if h.is_reversed else a)
            ends.append(a if h.is_reversed else b)
    return np.array(starts, dtype=np.int64), np.array(ends, dtype=np.int64)


def compared_with(gig, u, other, *, chromosome=0, other_chromosome=0, mode="first_mrca"):
    """
    Features of genome ``u`` found from its homology with another genome, ``other``: where
    that homology is reversed (``"reversed"``, e.g. an inversion), and where ``u`` has none
    (``"unmatched"``, e.g. an insertion in ``u``, or a deletion in ``other``, since their
    common ancestor). Any genome can be ``other``: an ancestor of ``u`` (e.g. a founder, or
    the founders' common ancestor), or another sample, so no reference is needed. The
    homology is found with :meth:`~giglib.Graph.find_homology`.

    :param giglib.Graph gig: The GIG
    :param int u: The genome whose features these are (they are in its coordinates)
    :param int other: The genome it is compared with
    :param int chromosome: The chromosome of ``u`` (default 0)
    :param int other_chromosome: The chromosome of ``other`` (default 0)
    :param str mode: The ``mode`` of :meth:`~giglib.Graph.find_homology` (default
        ``"first_mrca"``, which is enough without duplications)
    :return: A dict mapping ``"reversed"`` and ``"unmatched"`` to the starts and ends of
        their intervals in ``u``, as arrays (as for :func:`giglib.tools.viz.plot_genome`)
    :rtype: dict
    """
    if u == other and chromosome == other_chromosome:
        # Every position matches itself (find_homology leaves out this trivial homology)
        return {"reversed": _as_arrays([]), "unmatched": _as_arrays([])}
    homology = gig.find_homology(u, other, mode=mode, u_chromosome=chromosome, v_chromosome=other_chromosome)
    matched = intervals.normalise([(h.u.left, h.u.right) for h in homology])
    reversed_ = intervals.normalise([(h.u.left, h.u.right) for h in homology if h.is_reversed])
    unmatched = intervals.subtract([(0, gig.sequence_length(u, chromosome=chromosome))], matched)
    return {"reversed": _as_arrays(reversed_), "unmatched": _as_arrays(unmatched)}


def _as_arrays(pieces):
    # The starts and ends of a list of (left, right) intervals, as arrays
    return (
        np.array([left for left, _ in pieces], dtype=np.int64),
        np.array([right for _, right in pieces], dtype=np.int64),
    )


def painted(gig, u, founders, *, chromosome=0, mode="first_mrca"):
    """
    Paint genome ``u`` by its ancestry: for each of the ``founders`` (e.g. the genomes of
    the first generation of a simulation), the parts of ``u`` that descend from it. These
    are where the most recent common ancestor of ``u`` and the founder is the founder
    itself (found with :meth:`~giglib.Graph.find_homology`, which only traces back to the
    oldest founder). A genome with no recombination descends from one founder; each
    crossover in its ancestry can add a junction between the parts of two founders.

    :param giglib.Graph gig: The GIG
    :param int u: The genome to paint (its features are in its coordinates)
    :param list founders: The node IDs of the founders
    :param int chromosome: The chromosome of ``u`` (default 0)
    :param str mode: The ``mode`` of :meth:`~giglib.Graph.find_homology` (default
        ``"first_mrca"``)
    :return: A dict mapping each founder (its node ID) from which ``u`` descends to the
        starts and ends of the parts of ``u`` that descend from it, as arrays (as for
        :func:`giglib.tools.viz.plot_genome`)
    :rtype: dict
    """
    founders = [int(f) for f in founders]
    oldest = max(gig.nodes[f].time for f in founders) if founders else None
    result = {}
    for f in founders:
        if f == u:
            # A founder descends from itself, all of it (find_homology leaves out this
            # trivial homology)
            parts = [(0, gig.sequence_length(u, chromosome=chromosome))]
        else:
            homology = gig.find_homology(u, f, mode=mode, u_chromosome=chromosome, time_cutoff=oldest)
            parts = intervals.normalise([(h.u.left, h.u.right) for h in homology if h.mrca == f])
        if parts:
            result[f] = _as_arrays(parts)
    return result
