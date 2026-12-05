"""
Genome maps: drawing a genome as a bar, with its features (what is annotated on it, e.g. its
microsatellites and centromere) at their positions along it (see the visualisation design note).

The features of a genome are given as a mapping from each kind of feature (e.g.
``"microsatellite"``) to its intervals in that genome, as a pair of arrays: their starts and their
ends. :func:`features` gives these for a genome of a simulation with microsatellites (from its
:class:`~giglib.tools.simulation.microsatellites_forward.Loci`).
"""

import itertools

import numpy as np

from giglib import intervals

#: The colours of the kinds of feature drawn by default (others take the next colour of the
#: matplotlib colour cycle)
COLOURS = {"centromere": "#333333", "microsatellite": "#1f77b4"}


def features(loci, u):
    """
    The features of genome ``u`` of a
    :class:`~giglib.tools.simulation.microsatellites_forward.Loci`: its microsatellites,
    and its centromere if there is one, as a dict mapping each kind of feature to the
    starts and ends of its intervals, as arrays.

    :param loci: The loci of a set of genomes (e.g. ``sim.loci`` of a simulation)
    :param int u: The genome (node ID)
    :return: A dict mapping ``"microsatellite"`` (and ``"centromere"``, if there is one) to a
        pair of arrays: the starts and the ends of their intervals in ``u``
    :rtype: dict
    """
    starts, num_units = loci.arrays(u)
    ends = starts + loci.unit_lengths * num_units
    is_centromere = np.zeros(len(starts), dtype=bool)
    if loci.centromere is not None:
        is_centromere[loci.centromere] = True
    result = {"microsatellite": (starts[~is_centromere], ends[~is_centromere])}
    if loci.centromere is not None:
        result["centromere"] = (starts[is_centromere], ends[is_centromere])
    return result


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
        their intervals in ``u``, as arrays (as for :func:`plot_genome`)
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
        :func:`plot_genome`)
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


def plot_genome(length, features, *, left=0, right=None, ax=None, colours=None, legend=True):
    """
    Draw a genome as a bar of its length, with its features as blocks at their positions:
    e.g. ``plot_genome(gig.sequence_length(u), features(sim.loci, u))``. Each kind of
    feature is drawn in one colour, as bands across the bar, with an outline, so that
    features too short to show at the scale of the plot are still drawn, as lines of the
    same width (so their lengths only show when zoomed in). All the features are drawn, and
    ``left`` and ``right`` set the part shown, so that the plot can also be zoomed and
    panned interactively (e.g. with ``%matplotlib widget`` in Jupyter).

    This needs matplotlib, which is not a requirement of giglib itself.

    :param int length: The length of the genome
    :param dict features: A mapping from each kind of feature (a name, used in the legend)
        to the starts and ends of its intervals, as a pair of sequences (e.g. from
        :func:`features`)
    :param int left: The leftmost position shown (default 0)
    :param int right: The rightmost position shown (default: the length of the genome)
    :param ax: The matplotlib axes to draw on (default: a new figure)
    :param dict colours: The colour of each kind of feature (default: those in
        :data:`COLOURS`, then the matplotlib colour cycle)
    :param bool legend: Whether to add a legend of the kinds of feature (default True; e.g.
        False for all but one of several genomes drawn one above another)
    :return: The axes
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import EngFormatter

    if length <= 0:
        raise ValueError("The genome must have a positive length")
    right = length if right is None else right
    if not left < right:
        raise ValueError("left must be less than right")
    colours = {**COLOURS, **(colours or {})}
    features = {kind: (np.asarray(starts), np.asarray(ends)) for kind, (starts, ends) in features.items()}
    for kind, (starts, ends) in features.items():
        if len(starts) != len(ends):
            raise ValueError(f"The {kind} features must have as many ends as starts")
        if np.any(ends <= starts):
            raise ValueError(f"Each {kind} feature must end after it starts")
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 1.5))
    # The bar, except at the centromere, where the genome narrows to the centromere's band
    starts, ends = features.get("centromere", ([], []))
    centromere = intervals.normalise(list(zip(np.asarray(starts).tolist(), np.asarray(ends).tolist())))
    bar = intervals.subtract([(0, length)], centromere)
    ax.broken_barh([(a, b - a) for a, b in bar], (0.35, 0.3), facecolors="#dddddd", edgecolors="#999999", linewidth=0.5)
    cycle = itertools.cycle(plt.rcParams["axes.prop_cycle"].by_key()["color"])
    for kind, (starts, ends) in features.items():
        colour = colours[kind] if kind in colours else next(cycle)
        # Features are bands across the bar; a centromere is a narrower band, in place of
        # the bar, like the constriction of a chromosome
        height = (0.42, 0.16) if kind == "centromere" else (0.35, 0.3)
        ax.broken_barh(
            list(zip(starts.tolist(), (ends - starts).tolist())),
            height,
            facecolors=colour,
            edgecolors=colour,
            linewidth=0.5,
            # (so that features narrower than a pixel are all drawn as lines of one pixel,
            # rather than fainter or bolder depending on where they fall between pixels)
            antialiased=False,
            label=str(kind),
        )
    ax.set_xlim(left, right)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.xaxis.set_major_formatter(EngFormatter(unit="b"))
    ax.set_xlabel("position")
    if legend and features:
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    return ax
