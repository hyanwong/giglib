"""
Features recorded on *anchors*, and found again in the genomes that inherit them (see
:ref:`sec_design_annotations`): a simulator records each feature as an interval of an
anchor's genome (:func:`anchored`), and the pieces of it in any genome are then the
positions that descend from that interval (:func:`descent`). So a simulator's record of
its features is a cache, which can be worked out again from the GIG alone, e.g. to resume
a simulation (see :ref:`sec_design_simulators_resuming`). The rules that turn those pieces
into a simulator's own record (which copies of a transposable element can still transpose,
how the units of a microsatellite are counted) belong to the simulator.
"""

import collections

import numpy as np


class Anchor(collections.namedtuple("Anchor", "node, left, right, chromosome, info")):
    """
    One feature recorded on an anchor (see :func:`anchored`): the interval from ``left`` to
    ``right`` of ``chromosome`` of the genome of node ``node``, and ``info``, the dict that
    recorded it (so a simulator can keep what else it needs there, e.g. the length of a
    microsatellite's repeat unit).
    """

    __slots__ = ()


def anchored(gig, key, *, required=True):
    """
    The features recorded under ``key`` in the metadata of the *anchors* of a GIG: nodes at
    time +inf, which simplification keeps as roots, as long as any sample inherits from
    them. Each anchor's metadata
    maps ``key`` to a list of dicts, one per feature, each giving the feature's interval of
    the anchor's genome as ``"left"`` and ``"right"`` (and its chromosome as
    ``"chromosome"``, if not 0), with anything else the simulator needs. For example, the
    default homology root of a simulation with microsatellites records each locus, and the
    node of origin of a family of transposable elements records the element.

    :param giglib.Graph gig: The GIG
    :param str key: The key the features are recorded under
    :param bool required: If False, return an empty list, rather than raise an error, if
        no anchor records anything under ``key`` (default True)
    :return: The features, in order of their anchor, chromosome and position (an empty list if the
        anchors record no features)
    :rtype: list(Anchor)
    :raises ValueError: If no anchor records anything under ``key`` (and ``required``
        is True)
    """
    found, recorded = [], False
    for node in np.flatnonzero(np.isinf(gig.tables.nodes.time)).tolist():
        metadata = gig.tables.nodes[node].metadata
        if not isinstance(metadata, dict) or key not in metadata:
            continue
        recorded = True  # (an anchor can record an empty list, e.g. a simulation with no features)
        for info in metadata[key]:
            found.append(Anchor(node, int(info["left"]), int(info["right"]), int(info.get("chromosome", 0)), info))
    if not recorded and required:
        raise ValueError(f"The GIG records no features under {key!r} (in the metadata of nodes at time +inf)")
    if any(anchor.left >= anchor.right for anchor in found):
        raise ValueError(f"Each feature recorded under {key!r} must have left < right")
    return sorted(found, key=lambda anchor: (anchor.node, anchor.chromosome, anchor.left))


def descent(gig, features, *, nodes=None, keep=None):
    """
    The pieces of each feature of ``features`` (:class:`Anchor` objects, e.g. from
    :func:`anchored`) in the genomes that inherit it, found by tracing each feature down
    from its anchor (:meth:`giglib.Graph.trace_down`). Each piece says where it is in the
    genome (including its chromosome, which can differ from the anchor's, e.g. for a
    transposable element that moved between chromosomes), and how it maps back to the
    anchor's genome.

    :param giglib.Graph gig: The GIG
    :param list features: The features
    :param list nodes: The genomes to return (default: every genome reached). A genome that
        inherits no part of any feature is given an empty list for each
    :param keep: An optional function called as ``keep(node, pieces)`` at each genome, with
        the pieces of a feature that reached it, as a list of ``(index, Descent)`` pairs,
        where ``index`` is the feature's position in ``features``. It returns the pairs to
        record and carry on down, so a simulator can stop tracing a feature where its own
        rules say it has ended (e.g. at a mutated position of a transposable element). By
        default, all are kept
    :return: For each genome, the pieces of each feature, as a list in the same order as
        ``features``
    :rtype: dict(int, list(list(giglib.Descent)))
    """
    found = collections.defaultdict(lambda: [[] for _ in features])
    wanted = None if nodes is None else {int(u) for u in nodes}  # the genomes to record
    for index, feature in enumerate(features):

        def at_node(reached, descents, index=index):
            pieces = [(index, d) for d in descents]
            if keep is not None:
                pieces = keep(reached, pieces)
            if wanted is None or reached in wanted:
                for i, piece in pieces:
                    found[reached][i].append(piece)
            return [piece for _, piece in pieces]

        gig.trace_down(
            feature.node, chromosome=feature.chromosome, left=feature.left, right=feature.right, keep=at_node
        )
    if nodes is None:
        return dict(found)
    return {int(u): found[int(u)] for u in nodes}


def require_chromosome_0(found):
    """
    Check that every piece in ``found`` (as returned by :func:`descent`) is on chromosome 0,
    for a simulator whose record of its features only has positions on chromosome 0 (see
    :issue:`466`)

    :raises ValueError: If any piece is on another chromosome
    """
    for node, features in found.items():
        for pieces in features:
            for piece in pieces:
                if piece.segment.chromosome != 0:
                    raise ValueError(
                        f"A feature descends onto chromosome {piece.segment.chromosome} of node {node}: "
                        "only chromosome 0 is supported (see giglib issue 466)"
                    )
