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
#: matplotlib colour cycle). Repeat arrays (microsatellites and the centromere) are shades of
#: grey, and the genome itself is white, so that colours can be kept for other things (e.g.
#: paintings, or inversions).
COLOURS = {"centromere": "0.15", "microsatellite": "0.55"}


#: The most chevrons drawn along an interval (see :func:`plot_genome`), so that zooming in on a
#: long interval doesn't draw a great many
MAX_CHEVRONS = 1000


def unit_shade(unit_length):
    """
    The shade of grey in which a repeat array with repeat units of the given length is
    drawn: lighter for short units (``"0.75"`` for 1 position), darker for longer ones
    (``"0.35"`` for 6 positions or more), as a matplotlib grey level
    """
    return str(round(max(0.35, 0.75 - 0.08 * (unit_length - 1)), 2))


def features(loci, u):
    """
    The features of genome ``u`` of a
    :class:`~giglib.tools.simulation.microsatellites_forward.Loci`: its microsatellites,
    and its centromere if there is one, in the form taken by :func:`plot_genome`. The
    microsatellites are a group, of a kind for each length of repeat unit (e.g. ``"2 bp
    repeat"``), each with a shade of grey (:func:`unit_shade`), darker for longer units.

    :param loci: The loci of a set of genomes (e.g. ``sim.loci`` of a simulation)
    :param int u: The genome (node ID)
    :return: A dict mapping ``"microsatellite"`` to a dict mapping each length of repeat
        unit (as ``"N bp repeat"``) to the starts and ends of those microsatellites, and
        their shade, and ``"centromere"`` (if there is one) to its start and end
    :rtype: dict
    """
    starts, num_units = loci.arrays(u)
    ends = starts + loci.unit_lengths * num_units
    is_centromere = np.zeros(len(starts), dtype=bool)
    if loci.centromere is not None:
        is_centromere[loci.centromere] = True
    microsatellites = {}
    for unit in sorted(set(loci.unit_lengths[~is_centromere].tolist())):
        keep = ~is_centromere & (loci.unit_lengths == unit)
        microsatellites[f"{unit} bp repeat"] = (starts[keep], ends[keep], unit_shade(unit))
    result = {"microsatellite": microsatellites}
    if loci.centromere is not None:
        result["centromere"] = (starts[is_centromere], ends[is_centromere])
    return result


def founder_colours(founders):
    """
    Colours for painting genomes by founder (see :func:`painted`): one for each founder,
    from matplotlib's default palette (``tab10``) without its grey (which is kept for
    repeat arrays), so nine distinct colours, repeating after nine founders. Give it only
    the founders from which the genomes drawn descend (e.g. those in their paintings), as
    usually not all founders do, so that colours repeat less.

    :param list founders: The node IDs of the founders
    :return: A dict mapping each founder to its colour
    :rtype: dict
    """
    import matplotlib.pyplot as plt

    palette = [c for i, c in enumerate(plt.cm.tab10.colors) if i != 7]  # (7: grey)
    return {int(f): palette[i % len(palette)] for i, f in enumerate(founders)}


def homologous_intervals(gig, u, other, left, right, *, chromosome=0, other_chromosome=0, mode="first_mrca"):
    """
    The intervals of genome ``u`` that are homologous to the positions from ``left`` to
    ``right`` of another genome, ``other``, as features for :func:`plot_genome`, each running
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
    starts, ends = [], []
    for h in gig.find_homology(u, other, mode=mode, u_chromosome=chromosome, v_chromosome=other_chromosome):
        # The part of h in [left, right) of other, mapped back to u
        lo, hi = max(left, min(h.v.left, h.v.right)), min(right, max(h.v.left, h.v.right))
        if lo >= hi:
            continue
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


def plot_genome(
    length, features, *, left=0, right=None, ax=None, colours=None, outline=(), marks=(), legend=True, xaxis=True
):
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
        to the starts and ends of its intervals, as a pair of sequences, optionally with a
        colour for the kind as a third item; or to a dict of such kinds, which form a group,
        listed under its name in the legend (e.g. from :func:`features`, whose
        microsatellites are a group, of a kind for each length of repeat unit). An interval
        whose end is before its start is reversed (e.g. from :func:`homologous_intervals`),
        and the intervals of a kind with a reversed interval are drawn with chevrons showing
        their direction (only the chevrons, over other features, if its colour is ``"none"``)
    :param int left: The leftmost position shown (default 0)
    :param int right: The rightmost position shown (default: the length of the genome)
    :param ax: The matplotlib axes to draw on (default: a new figure)
    :param dict colours: The colour of each kind of feature. Kinds not given here have their
        own colour (the third item of ``features``) if any, else the default for their kind in
        :data:`COLOURS`, else black for marks, else the next of the matplotlib colour cycle
    :param outline: The kinds of feature (or groups of them) to draw with a black outline, e.g.
        to pick out microsatellites drawn over a painting (default: none)
    :param marks: The kinds of feature (or groups of them) to draw as marks, extending above and
        below the bar, so that they stand out however short they are, e.g. indels (default:
        none). Marks are black, unless given a colour
    :param bool legend: Whether to add a legend of the kinds of feature (default True; e.g.
        False for all but one of several genomes drawn one above another)
    :param bool xaxis: Whether to draw the axis of positions (default True; e.g. False for all
        but the lowest of several genomes drawn one above another)
    :return: The axes
    """
    import matplotlib.pyplot as plt

    if length <= 0:
        raise ValueError("The genome must have a positive length")
    right = length if right is None else right
    if not left < right:
        raise ValueError("left must be less than right")
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 1.5))
    kinds = list(_leaf_kinds(features))
    oriented = {name for name, _, starts, ends, _ in kinds if np.any(ends < starts)}
    colours = dict(colours or {})  # (the defaults come after features' own colours)
    # (the bar is half the height of the axes, in the middle)
    handles = _draw_genome(
        ax, length, kinds, 0.25, colours, oriented, right - left, set(outline), set(marks), height=0.5
    )
    _style_axes(ax, left, right)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    # (set either way, in case the axes are reused; tick_params, rather than removing the
    # ticks, as the axis may be shared)
    ax.spines["bottom"].set_visible(xaxis)
    ax.tick_params(axis="x", bottom=xaxis, labelbottom=xaxis)
    if not xaxis:
        ax.set_xlabel("")
    if legend and handles:
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1, 1), frameon=False, handler_map=_handler_map())
    return ax


def plot_genomes(
    gig,
    genomes,
    *,
    features=None,
    chromosome=0,
    mode="first_mrca",
    ax=None,
    colours=None,
    outline=(),
    marks=(),
    legend=True,
):
    """
    Draw several genomes one above another (the first at the top), each as in
    :func:`plot_genome`, with a band joining each segment of a genome to the segment of the
    genome below it with which it is homologous (found with
    :meth:`~giglib.Graph.find_homology`). Each end of a segment is joined to the homologous
    end of the other, so where their homology is reversed (e.g. an inversion that one has and
    the other doesn't), the band crosses over. Where a band joins features of the same kind in
    both genomes, it is drawn in a light shade of their colour (e.g. the same region, found
    with :func:`homologous_intervals`), and elsewhere in light grey. Where a genome has no
    homology with the next (e.g. an insertion), there is no band.

    This needs matplotlib, which is not a requirement of giglib itself.

    :param giglib.Graph gig: The GIG
    :param list genomes: The genomes (node IDs), in order from the top
    :param dict features: The features of each genome (a dict mapping genomes to features, in
        the form taken by :func:`plot_genome`), if any (default: none)
    :param int chromosome: The chromosome drawn (default 0)
    :param str mode: The ``mode`` of :meth:`~giglib.Graph.find_homology` (default
        ``"first_mrca"``)
    :param ax: The matplotlib axes to draw on (default: a new figure)
    :param dict colours: The colour of each kind of feature, as for :func:`plot_genome`
    :param outline: The kinds of feature (or groups) to draw with a black outline, as for
        :func:`plot_genome`
    :param marks: The kinds of feature (or groups) to draw as marks, extending above and below
        the bar, as for :func:`plot_genome`
    :param bool legend: Whether to add a legend (default True)
    :return: The axes
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Patch

    genomes = [int(u) for u in genomes]
    if len(genomes) == 0:
        raise ValueError("There must be at least one genome")
    features = {u: list(_leaf_kinds(features.get(u, {}))) for u in genomes} if features else {}
    # The colour of each kind of feature, the same in every genome
    colours = dict(colours or {})
    cycle = itertools.cycle(plt.rcParams["axes.prop_cycle"].by_key()["color"])
    for kinds in features.values():
        for name, group, _, _, own_colour in kinds:
            if name not in colours:
                colours[name] = _default_colour(name, group, own_colour, marks, cycle)
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 0.8 * len(genomes) + 0.6))
    # Genome i's bar is from base[i] to base[i] + 0.3, the first at the top
    base = [len(genomes) - 1 - i + 0.35 for i in range(len(genomes))]
    bands = []  # of homology
    feature_bands, feature_colours = [], []  # the parts of bands that join features of a kind
    for i, (u, v) in enumerate(zip(genomes, genomes[1:])):
        top, bottom = base[i], base[i + 1] + 0.3  # (the bottom of u's bar, the top of v's)
        v_intervals = {name: _sorted_intervals(starts, ends) for name, _, starts, ends, _ in features.get(v, [])}
        for h in gig.find_homology(u, v, mode=mode, u_chromosome=chromosome, v_chromosome=chromosome):
            # Each end of u's segment is joined to the homologous end of v's, so where v's runs
            # the other way (v.left > v.right), the band crosses over
            bands.append([(h.u.left, top), (h.u.right, top), (h.v.right, bottom), (h.v.left, bottom)])
            for name, _, starts, ends, _ in features.get(u, []):
                if name not in v_intervals or colours[name] == "none":
                    continue
                for left, right in intervals.intersect(_sorted_intervals(starts, ends), [(h.u.left, h.u.right)]):
                    # The part of the feature in u's segment, mapped to v, then only where v has
                    # the feature too, mapped back to u (so the band joins the overlap in both)
                    v_ends = h.map.interval(left, right)
                    for v_lo, v_hi in intervals.intersect([(min(v_ends), max(v_ends))], v_intervals[name]):
                        u_lo, u_hi = sorted(h.map.inverse().interval(v_lo, v_hi))
                        v_left, v_right = h.map.interval(u_lo, u_hi)  # (homologous to u_lo and u_hi)
                        feature_bands.append([(u_lo, top), (u_hi, top), (v_right, bottom), (v_left, bottom)])
                        feature_colours.append(_lighter(colours[name]))
    ax.add_collection(PolyCollection(bands, facecolors="0.85", edgecolors="none"))
    ax.add_collection(PolyCollection(feature_bands, facecolors=feature_colours, edgecolors="none"))
    # (a kind with a reversed interval in any genome is drawn with its direction in all of them)
    oriented = {name for kinds in features.values() for name, _, starts, ends, _ in kinds if np.any(ends < starts)}
    handles = {}
    longest = max(gig.sequence_length(u, chromosome=chromosome) for u in genomes)
    for u, y in zip(genomes, base):
        length = gig.sequence_length(u, chromosome=chromosome)
        for handle in _draw_genome(
            ax, length, features.get(u, []), y, colours, oriented, longest, set(outline), set(marks)
        ):
            handles.setdefault(handle.get_label(), handle)
    if bands:
        handles["homology"] = Patch(facecolor="0.85", label="homology")
    _style_axes(ax, 0, longest)
    ax.set_ylim(0, len(genomes))
    ax.set_yticks([y + 0.15 for y in base], [f"genome {u}" for u in genomes])
    ax.tick_params(axis="y", length=0)
    if legend and handles:
        handles = list(handles.values())
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1, 1), frameon=False, handler_map=_handler_map())
    return ax


def _leaf_kinds(features, group=None):
    """
    The kinds of feature in ``features`` (see :func:`plot_genome`), as tuples of their name,
    their group (or None), their starts and ends (as arrays), and their own colour (or None)
    """
    for name, value in features.items():
        if isinstance(value, dict):
            yield from _leaf_kinds(value, name)
            continue
        starts, ends, *own_colour = value
        starts, ends = np.asarray(starts), np.asarray(ends)
        if len(starts) != len(ends):
            raise ValueError(f"The {name} features must have as many ends as starts")
        if np.any(ends == starts):
            raise ValueError(f"Each {name} feature must have a length (its end must differ from its start)")
        yield name, group, starts, ends, (own_colour[0] if own_colour else None)


def _default_colour(name, group, own_colour, marks, cycle):
    # The colour of a kind of feature not given one by the caller: its own colour if it has one,
    # then the default for its kind (COLOURS), then black for marks, then the next colour of the
    # cycle
    if own_colour is not None:
        return own_colour
    if name in COLOURS:
        return COLOURS[name]
    if name in marks or group in marks:
        return "black"  # (marks are black, unless given a colour)
    return next(cycle)


def _sorted_intervals(starts, ends):
    # The intervals of a kind of feature, each from left to right, in order
    return intervals.normalise(list(zip(np.minimum(starts, ends).tolist(), np.maximum(starts, ends).tolist())))


def _lighter(colour):
    # A light shade of a colour (halfway to white)
    from matplotlib.colors import to_rgb

    return tuple(0.5 + 0.5 * c for c in to_rgb(colour))


# Chevrons, as open paths (so their lines can be thin or bold), pointing right and left
def _chevron(direction):
    from matplotlib.path import Path

    return Path([(-0.5 * direction, 1), (0.5 * direction, 0), (-0.5 * direction, -1)], [1, 2, 2])


def _draw_genome(ax, length, kinds, base, colours, oriented, scale, outline, marks, height=0.3):
    """
    Draw a genome as a bar from ``base`` to ``base + height`` (see :func:`plot_genome`), with its
    ``kinds`` of feature (from :func:`_leaf_kinds`), chevrons showing the direction of each
    interval of the ``oriented`` kinds (one every ``scale / 60`` positions, ``scale`` being the
    length of the plot), a black outline round the features of the kinds (or groups) in
    ``outline``, and the kinds (or groups) in ``marks`` extending above and below the bar, and
    return the handles for a legend of its features
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    cycle = itertools.cycle(plt.rcParams["axes.prop_cycle"].by_key()["color"])
    to_draw = []  # (name, group, starts, ends, colour)
    for name, group, starts, ends, own_colour in kinds:
        if name in colours:
            colour = colours[name]
        else:
            colour = _default_colour(name, group, own_colour, marks, cycle)
        to_draw.append((name, group, starts, ends, colour))
    # The bar, except at the centromere, where the genome narrows to the centromere's band
    centromere = [
        interval
        for name, _, starts, ends, _ in to_draw
        if name == "centromere"
        for interval in _sorted_intervals(starts, ends)
    ]
    bar = intervals.subtract([(0, length)], intervals.normalise(centromere))
    ax.broken_barh([(a, b - a) for a, b in bar], (base, height), facecolors="white", edgecolors="0.3", linewidth=0.8)
    handles = []  # for the legend
    listed_groups = set()
    for name, group, starts, ends, colour in to_draw:
        if group is not None and group not in listed_groups:
            # The group's name, with its kinds listed (indented) under it
            handles.append(Patch(facecolor="none", edgecolor="none", label=str(group)))
            listed_groups.add(group)
        label = str(name) if group is None else f"   {name}"
        edge = "black" if name in outline or group in outline else colour
        if isinstance(colour, str) and colour == "none" and name in oriented:
            # (drawn only as chevrons, so shown as a chevron)
            chevron = dict(marker=_chevron(1), markerfacecolor="none", markeredgecolor="0.1")
            handles.append(Line2D([], [], linestyle="none", **chevron, label=label))
        elif name in marks or group in marks:
            handles.append(_Mark(colour, label))  # (a mark across a piece of genome, as in the plot)
        elif name == "centromere":
            # (narrower than the boxes of other features, as it is in the plot)
            handles.append(Line2D([], [], color=colour, linewidth=4, solid_capstyle="butt", label=label))
        else:
            handles.append(Patch(facecolor=colour, edgecolor=edge, label=label))
        # Features are bands across the bar; a centromere is a narrower band, in place of
        # the bar, like the constriction of a chromosome
        if name == "centromere":
            band = (base + 0.25 * height, 0.5 * height)
        elif name in marks or group in marks:
            band = (base - 0.3 * height, 1.6 * height)  # (extending above and below the bar)
        else:
            band = (base, height)
        lefts, rights = np.minimum(starts, ends), np.maximum(starts, ends)
        unfilled = isinstance(colour, str) and colour == "none"  # (only its chevrons are drawn)
        ax.broken_barh(
            list(zip(lefts.tolist(), (rights - lefts).tolist())),
            band,
            facecolors=colour,
            edgecolors=edge,
            linewidth=0.5,
            # (so that features narrower than a pixel are all drawn as lines of one pixel,
            # rather than fainter or bolder depending on where they fall between pixels)
            antialiased=False,
        )
        if name in oriented:
            # A row of chevrons pointing along each interval, from its start towards its end:
            # thin forwards, bold reversed, so the two are easily told apart
            for start, end in zip(starts.tolist(), ends.tolist()):
                # (at most MAX_CHEVRONS, e.g. for a long feature when zoomed in)
                num = max(1, min(round(60 * abs(end - start) / scale), MAX_CHEVRONS))
                xs = [start + (end - start) * (i + 0.5) / num for i in range(num)]
                forwards = end > start
                ax.plot(
                    xs,
                    [base + height / 2] * num,
                    linestyle="none",
                    marker=_chevron(1 if forwards else -1),
                    markerfacecolor="none",
                    markeredgecolor="0.1" if unfilled else "white",
                    markeredgewidth=0.8 if forwards else 2,
                    markersize=6,
                )
    return handles


def _style_axes(ax, left, right):
    # The axes of a genome map: positions along the bottom, from left to right
    from matplotlib.ticker import EngFormatter

    ax.set_xlim(left, right)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_position(("outward", 6))  # (a little below the genomes, and any marks)
    ax.xaxis.set_major_formatter(EngFormatter(unit="b"))
    ax.set_xlabel("position")


class _Mark:
    """The legend entry for a kind of feature drawn as marks (see :func:`plot_genome`)"""

    def __init__(self, colour, label):
        self.colour, self.label = colour, label

    def get_label(self):
        return self.label


def _draw_mark(legend, handle, xdescent, ydescent, width, height, fontsize, transform):
    # A mark across a short piece of genome, as in the plot
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    left, bottom = -xdescent, -ydescent
    bar = Rectangle(
        (left, bottom + 0.25 * height), width, 0.5 * height, facecolor="white", edgecolor="0.3", linewidth=0.8
    )
    middle = left + width / 2
    mark = Line2D([middle, middle], [bottom - 0.1 * height, bottom + 1.1 * height], color=handle.colour, linewidth=2)
    bar.set_transform(transform)
    mark.set_transform(transform)
    return [bar, mark]


def _handler_map():
    # How to draw the legend entries that matplotlib doesn't know how to (marks)
    from matplotlib.legend_handler import HandlerBase

    class MarkHandler(HandlerBase):
        def create_artists(self, legend, handle, xdescent, ydescent, width, height, fontsize, transform):
            return _draw_mark(legend, handle, xdescent, ydescent, width, height, fontsize, transform)

    return {_Mark: MarkHandler()}
