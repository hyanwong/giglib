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


def plot_genome(length, features, *, left=0, right=None, ax=None, colours=None, legend=True):
    """
    Draw a genome as a bar of its length, with its features as blocks at their positions:
    e.g. ``plot_genome(gig.sequence_length(u), features(sim.loci, u))``. Each kind of
    feature is drawn in one colour, with an outline, so that features too short to show at
    the scale of the plot are still drawn (as lines). All the features are drawn, and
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
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 1.5))
    ax.broken_barh([(0, length)], (0.35, 0.3), facecolors="#dddddd", edgecolors="#999999", linewidth=0.5)
    cycle = itertools.cycle(plt.rcParams["axes.prop_cycle"].by_key()["color"])
    for kind, (starts, ends) in features.items():
        starts, ends = np.asarray(starts), np.asarray(ends)
        if len(starts) != len(ends):
            raise ValueError(f"The {kind} features must have as many ends as starts")
        if np.any(ends <= starts):
            raise ValueError(f"Each {kind} feature must end after it starts")
        colour = colours[kind] if kind in colours else next(cycle)
        # (a centromere is taller than the bar, as a constriction would be narrower)
        height = (0.15, 0.7) if kind == "centromere" else (0.3, 0.4)
        ax.broken_barh(
            list(zip(starts.tolist(), (ends - starts).tolist())),
            height,
            facecolors=colour,
            edgecolors=colour,
            linewidth=0.5,
            label=kind,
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
