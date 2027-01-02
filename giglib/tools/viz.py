"""
Plots of genomes and their homology (see the visualisation design note): genome maps of one
genome or several (:func:`plot_genome`, :func:`plot_genomes`), how genomes inherit from each other
(:func:`plot_inheritance`), and the homology between two
genomes, as a homology plot (akin to a dot plot) or a matrix (:func:`plot_homology`,
:func:`plot_homology_matrix`).

On a genome map, a genome is a bar, with its *features* (what is annotated on it, e.g. its
microsatellites and centromere) at their positions along it, given as a mapping from each kind of
feature (e.g. ``"microsatellite"``) to its intervals in that genome: a pair of arrays, of their
starts and ends. :func:`loci_features` gives these for a simulation with microsatellites, and
:mod:`giglib.tools.features` gives features found from homology. Repeat arrays are drawn in
greys, so that colours can be kept for other things.

These need matplotlib, which is not a requirement of giglib itself.
"""

import itertools

import numpy as np

from giglib import PositionMap, intervals
from giglib.tools.features import intervals_from_homology

#: The colours of the kinds of feature drawn by default (others take the next colour of the
#: matplotlib colour cycle). Repeat arrays (microsatellites and the centromere) are shades of
#: grey, and the genome itself is white, so that colours can be kept for other things (e.g.
#: paintings, or inversions).
COLOURS = {"centromere": "0.15", "microsatellite": "0.55"}


#: The most chevrons drawn along an interval (see :func:`plot_genome`), so that zooming in on a
#: long interval doesn't draw a great many
MAX_CHEVRONS = 1000

#: How far each genome is moved along the plot, for each alignment of :func:`plot_genomes`, as
#: a fraction of how much shorter it is than the longest genome
_ALIGNMENTS = {"left": 0, "centre": 0.5, "right": 1}

#: The height of each genome's bar in :func:`plot_genomes` and :func:`plot_inheritance`, in
#: rows (so that bands fill the rest)
_BAR_HEIGHT = 0.3

#: The colour of the bands joining genomes, and its opacity (so that a band is light grey,
#: and darker where bands overlap), and the opacity of the parts of bands that join features
#: of a kind, in the features' colour, drawn over the grey
_BAND_COLOUR = "0.5"
_BAND_ALPHA = 0.3
_FEATURE_BAND_ALPHA = 0.5
# Which bands plot_inheritance draws, and the colour of its dotted lines not in a feature's colour
_BAND_CHOICES = ("all", "features", "none")
_LINE_COLOUR = "0.2"


def unit_shade(unit_length):
    """
    The shade of grey in which a repeat array with repeat units of the given length is
    drawn: lighter for short units (``"0.75"`` for 1 position), darker for longer ones
    (``"0.35"`` for 6 positions or more), as a matplotlib grey level
    """
    return str(round(max(0.35, 0.75 - 0.08 * (unit_length - 1)), 2))


def loci_features(loci, u, *, chromosome=0):
    """
    The features of a chromosome of genome ``u`` of a
    :class:`~giglib.tools.simulation.microsatellites_forward.Loci`: its microsatellites,
    and its centromere if there is one, in the form taken by :func:`plot_genome`. The
    microsatellites are a group, of a kind for each length of repeat unit (e.g. ``"2 bp
    repeat"``), each with a shade of grey (:func:`unit_shade`), darker for longer units.

    :param loci: The loci of a set of genomes (e.g. ``sim.loci`` of a simulation)
    :param int u: The genome (node ID)
    :param int chromosome: The chromosome (default 0)
    :return: A dict mapping ``"microsatellite"`` to a dict mapping each length of repeat
        unit (as ``"N bp repeat"``) to the starts and ends of those microsatellites, and
        their shade, and ``"centromere"`` (if there is one) to its start and end
    :rtype: dict
    """
    on = loci.chromosomes == chromosome
    starts, num_units = loci.arrays(u)
    unit_lengths = loci.unit_lengths[on]
    starts = starts[on]
    ends = starts + unit_lengths * num_units[on]
    is_centromere = np.zeros(len(loci.unit_lengths), dtype=bool)
    if loci.centromere is not None:
        is_centromere[loci.centromere] = True
    is_centromere = is_centromere[on]
    microsatellites = {}
    for unit in sorted(set(unit_lengths[~is_centromere].tolist())):
        keep = ~is_centromere & (unit_lengths == unit)
        microsatellites[f"{unit} bp repeat"] = (starts[keep], ends[keep], unit_shade(unit))
    result = {"microsatellite": microsatellites}
    if np.any(is_centromere):
        result["centromere"] = (starts[is_centromere], ends[is_centromere])
    return result


def founder_colours(founders):
    """
    Colours for painting genomes by founder (see :func:`~giglib.tools.features.painted`): one for each founder,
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


def direction_handles(forwards="forwards", backwards="reversed", colour="0.1"):
    """
    Legend entries for the chevrons that show the direction of features (see
    :func:`plot_genome`): thin for forwards, bold for reversed, as in the plot. Draw them with
    ``numpoints`` of 3 or more in the legend, to show a row of chevrons, e.g.
    ``ax.legend(handles=direction_handles(), numpoints=4)``.

    :param str forwards: The label for forwards (default ``"forwards"``)
    :param str backwards: The label for reversed (default ``"reversed"``)
    :param colour: The colour of the chevrons (default: dark grey, as for features drawn only as
        chevrons)
    :return: The two legend entries, forwards then reversed
    :rtype: list
    """
    from matplotlib.lines import Line2D

    return [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=_chevron(direction),
            markerfacecolor="none",
            markeredgecolor=colour,
            markeredgewidth=width,
            markersize=6,
            label=label,
        )
        for direction, width, label in [(1, 0.8, forwards), (-1, 2, backwards)]
    ]


def plot_genome(
    length,
    features,
    *,
    left=0,
    right=None,
    ax=None,
    colours=None,
    outline=(),
    marks=(),
    arrows=(),
    legend=True,
    xaxis=True,
):
    """
    Draw a genome as a bar of its length, with its features as blocks at their positions:
    e.g. ``plot_genome(gig.sequence_length(u), loci_features(sim.loci, u))``. Each kind of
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
        listed under its name in the legend (e.g. from :func:`loci_features`, whose
        microsatellites are a group, of a kind for each length of repeat unit). An interval
        whose end is before its start is reversed (e.g. from :func:`~giglib.tools.features.homologous_intervals`),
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
    :param arrows: The kinds of feature (or groups of them) to draw as arrows, each interval a
        block with a pointed end showing its direction (pointing left if its end is before
        its start), rather than as bands with chevrons: e.g. genes, or the units of a
        structurally variable locus (default: none)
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
    oriented = _oriented(kinds, colours or {})
    colours = dict(colours or {})  # (the defaults come after features' own colours)
    # (the bar is half the height of the axes, in the middle)
    handles = _draw_genome(
        ax, length, kinds, 0.25, colours, oriented, right - left, set(outline), set(marks), set(arrows), height=0.5
    )
    _style_axes(ax, left, right, xaxis)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    if legend:
        _add_legend(ax, handles)
    return ax


def plot_genomes(
    gig,
    genomes,
    *,
    features=None,
    chromosome=0,
    mode="first_mrca",
    align="left",
    directions=None,
    ax=None,
    colours=None,
    outline=(),
    marks=(),
    arrows=(),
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
    with :func:`~giglib.tools.features.homologous_intervals`), and elsewhere in light grey.
    The bands are translucent, so where several overlap (e.g. joining the copies of a
    duplicated region to one region of the next genome), they are darker. Where a genome has
    no homology with the next (e.g. an insertion), there is no band.

    The genomes are aligned at their left ends, with an axis of positions shared by all of
    them, unless ``align`` is ``"centre"`` or ``"right"`` (e.g. for genomes of very different
    lengths), in which case positions don't line up, so each genome's ends are labelled with
    its positions instead.

    This needs matplotlib, which is not a requirement of giglib itself.

    :param giglib.Graph gig: The GIG
    :param list genomes: The genomes (node IDs), in order from the top
    :param dict features: The features of each genome (a dict mapping genomes to features, in
        the form taken by :func:`plot_genome`), if any (default: none)
    :param int chromosome: The chromosome drawn (default 0)
    :param str mode: The ``mode`` of :meth:`~giglib.Graph.find_homology` (default
        ``"first_mrca"``)
    :param str align: Where the genomes are aligned: ``"left"`` (the default), ``"centre"`` or
        ``"right"``
    :param bool directions: Where to show the direction of each genome's material relative
        to the first genome (the top one), as chevrons along the bars (pointing left where it is reversed,
        e.g. through an inversion). If None (default), only where some of the genomes drawn
        are reversed relative to it: along the material homologous to those parts of it, in
        every genome. If True, along all the material; if False, nowhere (chevrons are then
        only drawn for features that have them)
    :param ax: The matplotlib axes to draw on (default: a new figure)
    :param dict colours: The colour of each kind of feature, as for :func:`plot_genome`
    :param outline: The kinds of feature (or groups) to draw with a black outline, as for
        :func:`plot_genome`
    :param marks: The kinds of feature (or groups) to draw as marks, extending above and below
        the bar, as for :func:`plot_genome`
    :param arrows: The kinds of feature (or groups) to draw as arrows, as for
        :func:`plot_genome`
    :param bool legend: Whether to add a legend (default True)
    :return: The axes
    """
    import matplotlib.pyplot as plt

    genomes = [int(u) for u in genomes]
    if len(genomes) == 0:
        raise ValueError("There must be at least one genome")
    _check_choice("align", align, _ALIGNMENTS)
    features = _with_directions(gig, genomes, features, directions, genomes[0], chromosome, mode)
    kinds, colours = _kinds_and_colours(genomes, features, colours, marks)
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 0.8 * len(genomes) + 0.6))
    lengths = [gig.sequence_length(u, chromosome=chromosome) for u in genomes]
    longest = max(lengths)
    # Where each genome's bar is drawn: from x along the plot, and from y up (the first at the top)
    x = [_ALIGNMENTS[align] * (longest - length) for length in lengths]
    y = [len(genomes) - 1 - i + (1 - _BAR_HEIGHT) / 2 for i in range(len(genomes))]
    bands = []  # of homology
    feature_bands, feature_colours = [], []  # the parts of bands that join features of a kind
    joinable = {u: _joinable(kinds[u], colours) for u in genomes}
    for i, (u, v) in enumerate(zip(genomes, genomes[1:])):
        u_x, v_x = x[i], x[i + 1]
        top, bottom = y[i], y[i + 1] + _BAR_HEIGHT  # (the bottom of u's bar, the top of v's)
        for h in gig.find_homology(u, v, mode=mode, u_chromosome=chromosome, v_chromosome=chromosome):
            bands.append(_band(u_x + h.u.left, u_x + h.u.right, top, v_x + h.v.left, v_x + h.v.right, bottom))
            for u_lo, u_hi, v_left, v_right, colour in _feature_joins(
                joinable[u], joinable[v], colours, (h.u.left, h.u.right), h.map
            ):
                feature_bands.append(_band(u_x + u_lo, u_x + u_hi, top, v_x + v_left, v_x + v_right, bottom))
                feature_colours.append(colour)
    _draw_bands(ax, bands, _BAND_COLOUR, _BAND_ALPHA)
    _draw_bands(ax, feature_bands, feature_colours, _FEATURE_BAND_ALPHA)
    bars = list(zip(genomes, x, y, lengths))
    handles = _draw_bars(ax, bars, kinds, colours, longest, outline, marks, arrows, label_ends=align != "left")
    if bands:
        handles.append(_band_handle("homology"))
    _style_axes(ax, 0, longest, xaxis=align == "left")
    ax.set_ylim(0, len(genomes))
    ax.set_yticks([base + _BAR_HEIGHT / 2 for base in y], [f"genome {u}" for u in genomes])
    ax.tick_params(axis="y", length=0)
    if legend:
        _add_legend(ax, handles)
    return ax


def inheritance_layout(gig, rows, *, chromosome=0, align="centre"):
    """
    Where :func:`plot_inheritance` draws each genome: the rows one above another (the first at
    the top), each with its genomes side by side, from left to right, separated by a tenth of
    the length of the longest genome, and centred on the widest row (or, with ``align``,
    aligned with its left or right end). Each genome is a bar 0.3 high, in the middle of its
    row, which is 1 high, so that more can be drawn on the same axes at the same places (e.g.
    segments of homology, on top of the bars, or arrows between them): position ``p`` of
    genome ``u`` is drawn at ``layout[u][0] + p``.

    :param giglib.Graph gig: The GIG
    :param list rows: The rows of genomes (node IDs), from the top, each a list of genomes
        from left to right
    :param int chromosome: The chromosome drawn (default 0)
    :param str align: Where the rows are aligned: ``"centre"`` (the default), ``"left"`` or
        ``"right"``
    :return: A dict mapping each genome to the position of the bottom left corner of its bar,
        as (x, y), where x is in positions along the plot, and y counts the rows from the
        bottom, from 0 (so the bar of a genome in the bottom row is from 0.35 to 0.65)
    :rtype: dict
    """
    _check_choice("align", align, _ALIGNMENTS)
    rows = [[int(u) for u in row] for row in rows]
    genomes = [u for row in rows for u in row]
    if len(genomes) == 0:
        raise ValueError("There must be at least one genome")
    if len(set(genomes)) < len(genomes):
        raise ValueError("Each genome can only be drawn once")
    lengths = {u: gig.sequence_length(u, chromosome=chromosome) for u in genomes}
    gap = max(lengths.values()) / 10
    widths = [sum(lengths[u] for u in row) + gap * (len(row) - 1) for row in rows]
    layout = {}
    for i, (row, width) in enumerate(zip(rows, widths)):
        x = _ALIGNMENTS[align] * (max(widths) - width)
        for u in row:
            layout[u] = (x, len(rows) - 1 - i + (1 - _BAR_HEIGHT) / 2)
            x += lengths[u] + gap
    return layout


def plot_inheritance(
    gig,
    rows,
    *,
    features=None,
    labels=None,
    chromosome=0,
    bands="all",
    lines=(),
    align="centre",
    label_ends=True,
    directions=None,
    ax=None,
    colours=None,
    outline=(),
    marks=(),
    arrows=(),
    legend=True,
):
    """
    Draw how genomes inherit from each other, e.g. in a small pedigree: the genomes in rows
    (placed by :func:`inheritance_layout`), older ones above, each as in :func:`plot_genome`,
    with a band for each iedge between genomes drawn, joining the interval of the child (at
    the top of its bar) to the interval of the parent it inherits (at the bottom of the
    parent's bar). Each end of the child's interval is joined to the corresponding end of the
    parent's, so the band of an inversion crosses over, as in :func:`plot_genomes`. Where a
    band joins features of the same kind in both genomes, it is drawn in a light shade of
    their colour, and elsewhere in light grey. The bands are translucent, so where several
    overlap (e.g. from the two copies of a tandem duplication, to one region of the parent),
    they are darker. The genomes don't share an axis of positions, so each genome's ends are
    labelled with its positions instead, unless ``label_ends`` is False.

    With ``bands="features"``, only the parts of the bands that join features are drawn (e.g.
    to follow one region down the rows), and with ``bands="none"``, no bands are. The iedges in
    ``lines`` are drawn as dotted lines instead of bands, from the middle of the parent's
    interval to the middle of the child's (e.g. to show where a transposed copy came from,
    without a wide band across the plot): in the colour of a feature if the iedge joins it in
    both genomes all along, and otherwise in dark grey. More (e.g. arrows or notes) can be
    drawn at the places given by :func:`inheritance_layout`.

    This needs matplotlib, which is not a requirement of giglib itself.

    :param giglib.Graph gig: The GIG
    :param list rows: The rows of genomes (node IDs), from the top, each a list of genomes
        from left to right. Parents are expected to be above their children
    :param dict features: The features of each genome (a dict mapping genomes to features, in
        the form taken by :func:`plot_genome`), if any (default: none)
    :param dict labels: The label of each genome, drawn to the left of its bar (default: its
        node ID)
    :param int chromosome: The chromosome drawn (default 0)
    :param str bands: Which bands are drawn: ``"all"`` (the default), ``"features"`` (only
        the parts that join features) or ``"none"``
    :param lines: The IDs of the iedges to draw as dotted lines, rather than bands
    :param str align: Where the rows are aligned, as for :func:`inheritance_layout`
        (default ``"centre"``)
    :param bool label_ends: Whether to label the ends of each genome with its positions
        (default True)
    :param bool directions: Where to show the direction of each genome's material relative
        to the first genome in the top row (e.g. a common ancestor), as chevrons along the
        bars (pointing left where it is reversed, e.g. through an inversion). If None
        (default), only where some of the genomes drawn are reversed relative to it: along
        the material homologous to those parts of it, in every genome. If True, along all
        the material; if False, nowhere (chevrons are then only drawn for features that
        have them)
    :param ax: The matplotlib axes to draw on (default: a new figure)
    :param dict colours: The colour of each kind of feature, as for :func:`plot_genome`
    :param outline: The kinds of feature (or groups) to draw with a black outline, as for
        :func:`plot_genome`
    :param marks: The kinds of feature (or groups) to draw as marks, extending above and below
        the bar, as for :func:`plot_genome`
    :param arrows: The kinds of feature (or groups) to draw as arrows, as for
        :func:`plot_genome`
    :param bool legend: Whether to add a legend (default True)
    :return: The axes
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    _check_choice("bands", bands, _BAND_CHOICES)
    lines = {int(i) for i in lines}
    layout = inheritance_layout(gig, rows, chromosome=chromosome, align=align)
    labels = labels or {}
    first = next(u for row in rows for u in row)  # (the first genome in the top row that has any)
    features = _with_directions(gig, layout, features, directions, first, chromosome)
    kinds, colours = _kinds_and_colours(layout, features, colours, marks)
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 0.8 * len(rows) + 0.6))
    grey_bands = []  # of inheritance, through iedges
    feature_bands, feature_colours = [], []  # the parts of bands that join features of a kind
    dotted, dotted_colours = [], []  # the lines drawn instead of bands
    joinable = {u: _joinable(kinds[u], colours) for u in layout}
    for child, (child_x, child_y) in layout.items():
        for ie in gig.iedges_for_child(child, chromosome=chromosome):
            if ie.parent not in layout or ie.parent_chromosome != chromosome:
                continue
            parent_x, parent_y = layout[ie.parent]
            # (from the bottom of the parent's bar to the top of the child's)
            top, bottom = parent_y, child_y + _BAR_HEIGHT
            child_interval = (ie.child_left, ie.child_right)
            to_parent = PositionMap.from_iedge(ie)
            joins = _feature_joins(joinable[child], joinable[ie.parent], colours, child_interval, to_parent)
            if ie.id in lines:
                # (in a feature's colour if it joins the feature all along the iedge)
                whole = [colour for lo, hi, _, _, colour in joins if (lo, hi) == child_interval]
                dotted.append(
                    [
                        (parent_x + (ie.parent_left + ie.parent_right) / 2, top),
                        (child_x + (ie.child_left + ie.child_right) / 2, bottom),
                    ]
                )
                dotted_colours.append(whole[0] if whole else _LINE_COLOUR)
                continue
            if bands == "all":
                grey_bands.append(
                    _band(
                        parent_x + ie.parent_left,
                        parent_x + ie.parent_right,
                        top,
                        child_x + ie.child_left,
                        child_x + ie.child_right,
                        bottom,
                    )
                )
            if bands != "none":
                for child_lo, child_hi, parent_left, parent_right, colour in joins:
                    feature_bands.append(
                        _band(
                            parent_x + parent_left,
                            parent_x + parent_right,
                            top,
                            child_x + child_lo,
                            child_x + child_hi,
                            bottom,
                        )
                    )
                    feature_colours.append(colour)
    _draw_bands(ax, grey_bands, _BAND_COLOUR, _BAND_ALPHA)
    _draw_bands(ax, feature_bands, feature_colours, _FEATURE_BAND_ALPHA)
    # (at the bars' zorder, 1, and added before them, so a line passing a row goes behind its bars)
    ax.add_collection(LineCollection(dotted, colors=dotted_colours, linestyles=":", linewidths=2, zorder=1))
    lengths = {u: gig.sequence_length(u, chromosome=chromosome) for u in layout}
    width = max(x + lengths[u] for u, (x, _) in layout.items())
    bars = [(u, x, y, lengths[u]) for u, (x, y) in layout.items()]
    handles = _draw_bars(ax, bars, kinds, colours, width, outline, marks, arrows, label_ends=label_ends)
    for u, (x, y) in layout.items():
        ax.annotate(
            str(labels.get(u, u)),
            (x, y + _BAR_HEIGHT / 2),
            xytext=(-6, 0),
            textcoords="offset points",
            ha="right",
            va="center",
        )
    if grey_bands:
        handles.append(_band_handle("inherited"))
    _style_axes(ax, 0, width, xaxis=False)
    ax.set_ylim(0, len(rows))
    ax.set_yticks([])
    if legend:
        _add_legend(ax, handles)
    return ax


def _band(top_left, top_right, top, bottom_left, bottom_right, bottom):
    # A band joining an interval at the top to an interval at the bottom: each end at the top
    # is joined to the corresponding end at the bottom, so where the bottom one runs the other
    # way (bottom_left > bottom_right, e.g. an inversion), the band crosses over
    return [(top_left, top), (top_right, top), (bottom_right, bottom), (bottom_left, bottom)]


def _joinable(kinds, colours):
    """
    The intervals of each kind of feature of a genome (given as ``kinds``, from
    :func:`_leaf_kinds`) that bands can join, sorted, as a dict: all but those drawn only as
    chevrons (coloured ``"none"``). Found once per genome, for :func:`_feature_joins`. A kind
    in several groups (e.g. ``"region"`` in two) has the intervals of all of them
    """
    starts_and_ends = {}
    for name, _, starts, ends, _ in kinds:
        if not (isinstance(colours[name], str) and colours[name] == "none"):
            all_starts, all_ends = starts_and_ends.setdefault(name, ([], []))
            all_starts.extend(np.asarray(starts).tolist())
            all_ends.extend(np.asarray(ends).tolist())
    return {name: _sorted_intervals(starts, ends) for name, (starts, ends) in starts_and_ends.items()}


def _feature_joins(a_features, b_features, colours, a_interval, a_to_b):
    """
    Where an interval of genome ``a``, mapped to genome ``b`` by the
    :class:`~giglib.PositionMap` ``a_to_b`` (of a segment of homology, or of an iedge), joins
    features of the same kind in both genomes (given by :func:`_joinable`), as (a_left,
    a_right, b_left, b_right, colour): b's ends are those homologous to a's, so
    b_left > b_right where the map is reversed
    """
    joins = []
    for name, a_intervals in a_features.items():
        if name not in b_features:
            continue
        for left, right in intervals.intersect(a_intervals, [a_interval]):
            # The part of the feature in a's interval, mapped to b, then only where b has the
            # feature too, mapped back to a (so the join is of the overlap in both)
            b_ends = a_to_b.interval(left, right)
            for b_lo, b_hi in intervals.intersect([(min(b_ends), max(b_ends))], b_features[name]):
                a_lo, a_hi = sorted(a_to_b.inverse().interval(b_lo, b_hi))
                joins.append((a_lo, a_hi, *a_to_b.interval(a_lo, a_hi), colours[name]))
    return joins


def _check_choice(name, value, choices):
    if value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(map(repr, choices))}")


def _draw_bands(ax, bands, colours, alpha):
    from matplotlib.collections import PolyCollection

    ax.add_collection(PolyCollection(bands, facecolors=colours, edgecolors="none", alpha=alpha))


def _band_handle(label):
    # The legend entry for the bands, as a single band is drawn
    from matplotlib.patches import Patch

    return Patch(facecolor=_BAND_COLOUR, alpha=_BAND_ALPHA, label=label)


def _with_directions(gig, genomes, features, directions, reference, chromosome, mode="first_mrca"):
    # The features of each genome, plus the direction of its material relative to the
    # reference genome, drawn only as chevrons (see the directions parameter of
    # plot_genomes): along all of it if directions is True, nowhere if False, and if None,
    # only along the material homologous to the parts of the reference that are reversed in
    # at least one of the genomes. The homology is found as in the plot (with `mode`), once
    # for each genome
    if not any(directions is value for value in (None, True, False)):  # (not e.g. 0 or 1)
        raise ValueError(f"directions must be None, True or False, not {directions!r}")
    if directions is False:
        return features
    reference = int(reference)
    homology = {
        u: gig.find_homology(u, reference, mode=mode, u_chromosome=chromosome, v_chromosome=chromosome)
        for u in genomes
        if u != reference
    }
    if directions is True:
        # (none if the reference has no material on this chromosome)
        regions = intervals.normalise([(0, gig.sequence_length(reference, chromosome=chromosome))])
    else:
        reversed_parts = [
            (min(h.v.left, h.v.right), max(h.v.left, h.v.right))
            for records in homology.values()
            for h in records
            if h.is_reversed
        ]
        regions = intervals.normalise(reversed_parts)
    if not regions:
        return features
    features = dict(features or {})
    for u in dict.fromkeys(genomes):  # (each genome once, though it may be drawn more than once)
        own = features.get(u, {})
        # (a group of that name would be replaced too, as well as a kind of feature)
        if "direction" in own or any(name == "direction" for name, *_ in _leaf_kinds(own)):
            raise ValueError(
                f"Genome {u} has a feature or group named 'direction', which would be hidden by the chevrons "
                "showing directions: rename it, or pass directions=False"
            )
        if u == reference:
            lefts, rights = zip(*regions)
            starts, ends = np.array(lefts, dtype=np.int64), np.array(rights, dtype=np.int64)
        else:
            starts, ends = intervals_from_homology(homology[u], regions)
        if len(starts) > 0:
            features[u] = {**features.get(u, {}), "direction": (starts, ends, "none")}
    return features


def _oriented(kinds, colours):
    # The names of the kinds of feature (from _leaf_kinds) drawn with chevrons: those with a
    # reversed interval, and those of colour "none", which are only drawn as chevrons
    return {
        name
        for name, _, starts, ends, own_colour in kinds
        if np.any(ends < starts) or _is_none(colours.get(name, own_colour))
    }


def _is_none(colour):
    return isinstance(colour, str) and colour == "none"


def _kinds_and_colours(genomes, features, colours, marks):
    # The kinds of feature of each genome (from _leaf_kinds), and the colour of each kind, the
    # same in every genome
    import matplotlib.pyplot as plt

    features = features or {}
    kinds = {u: list(_leaf_kinds(features.get(u, {}))) for u in genomes}
    colours = dict(colours or {})
    cycle = itertools.cycle(plt.rcParams["axes.prop_cycle"].by_key()["color"])
    for genome_kinds in kinds.values():
        for name, group, _, _, own_colour in genome_kinds:
            if name not in colours:
                colours[name] = _default_colour(name, group, own_colour, marks, cycle)
    return kinds, colours


def _draw_bars(ax, bars, kinds, colours, scale, outline, marks, arrows, label_ends):
    """
    Draw the genomes of ``bars``, given as (genome, x, y, length), each a bar from ``x`` along
    the plot and from ``y`` up, with its ``kinds`` of feature (see :func:`_draw_genome`), and
    with the positions of its ends labelled if ``label_ends``, and return the handles for a
    legend of their features (one for each kind)
    """
    from matplotlib.ticker import EngFormatter

    # (a kind with a reversed interval in any genome is drawn with its direction in all of them)
    oriented = _oriented([kind for k in kinds.values() for kind in k], colours)
    outline, marks, arrows = set(outline), set(marks), set(arrows)  # (once, in case they are iterators)
    handles = {}
    for u, x, y, length in bars:
        for handle in _draw_genome(ax, length, kinds[u], y, colours, oriented, scale, outline, marks, arrows, offset=x):
            handles.setdefault(handle.get_label(), handle)
        if label_ends:
            for position, end in [(0, x), (length, x + length)]:
                ax.annotate(
                    EngFormatter(unit="b")(position),
                    (end, y),
                    xytext=(0, -2),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    fontsize=8,
                )
    return list(handles.values())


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


# Chevrons, as open paths (so their lines can be thin or bold), pointing right and left


def _chevron(direction):
    from matplotlib.path import Path

    return Path([(-0.5 * direction, 1), (0.5 * direction, 0), (-0.5 * direction, -1)], [1, 2, 2])


def _draw_genome(
    ax, length, kinds, base, colours, oriented, scale, outline, marks, arrows, height=_BAR_HEIGHT, offset=0
):
    """
    Draw a genome as a bar from ``base`` to ``base + height`` (see :func:`plot_genome`), starting
    ``offset`` along the plot (so that its position 0 is drawn at ``offset``), with its
    ``kinds`` of feature (from :func:`_leaf_kinds`), chevrons showing the direction of each
    interval of the ``oriented`` kinds (one every ``scale / 60`` positions, ``scale`` being the
    length of the plot), a black outline round the features of the kinds (or groups) in
    ``outline``, the kinds (or groups) in ``marks`` extending above and below the bar, and
    those in ``arrows`` drawn as arrows, and return the handles for a legend of its features
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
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
    centromere = intervals.normalise(centromere)
    bar = intervals.subtract([(0, length)], centromere)
    ax.broken_barh(
        [(offset + a, b - a) for a, b in bar], (base, height), facecolors="white", edgecolors="0.3", linewidth=0.8
    )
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
            # (drawn only as chevrons, so shown as a chevron: reversed, and bold, if all its
            # intervals are reversed, as in the plot)
            backwards = bool(np.all(ends < starts))
            chevron = dict(
                marker=_chevron(-1 if backwards else 1),
                markerfacecolor="none",
                markeredgecolor="0.1",
                markeredgewidth=2 if backwards else 0.8,
            )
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
        unfilled = isinstance(colour, str) and colour == "none"  # (only its chevrons are drawn)
        if (name in arrows or group in arrows) and not unfilled:
            # Each interval a block with a pointed end, pointing from its start to its end, across
            # the feature's band. (A feature with no colour is still drawn only as chevrons, as an
            # arrow with no colour couldn't be seen.)
            # Cut at the centromere, as bands are (unless it is a mark, or the centromere itself),
            # with the point only on the piece that holds the arrow's end
            cut = name != "centromere" and name not in marks and group not in marks
            polygons = []
            for start, end in zip(starts.tolist(), ends.tolist()):
                pieces = [(min(start, end), max(start, end))]
                if cut:
                    pieces = intervals.subtract(pieces, centromere)
                # Only the piece nearest the end is pointed (even if the end is in the centromere)
                last = len(pieces) - 1 if end > start else 0
                for i, (left, right) in enumerate(pieces):
                    a, b = (left, right) if end > start else (right, left)  # (from start towards end)
                    polygons.append(_arrow(offset + a, offset + b, *band, scale, pointed=i == last))
            ax.add_collection(
                PolyCollection(
                    polygons,
                    facecolors=colour,
                    edgecolors=edge,
                    linewidths=0.5,
                    gid="arrows",  # (e.g. to find them in an SVG)
                )
            )
            continue
        # (each interval drawn separately, even where they touch, e.g. tandem copies)
        pieces = sorted(zip(np.minimum(starts, ends).tolist(), np.maximum(starts, ends).tolist()))
        if name != "centromere" and name not in marks and group not in marks:
            # (filled across the bar, so cut at the centromere, as the bar is)
            pieces = intervals.subtract(pieces, centromere)
        ax.broken_barh(
            [(offset + left, right - left) for left, right in pieces],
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
                xs = [offset + start + (end - start) * (i + 0.5) / num for i in range(num)]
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


def _arrow(start, end, base, height, scale, pointed=True):
    # The corners of an arrow from start to end (pointing left if end < start), across a bar
    # from base to base + height: a block with a pointed end, whose point is at most a
    # fortieth of the plot's length (scale) long, and at most half the arrow's length (or a
    # plain block, if not pointed)
    point = min(scale / 40, abs(end - start) / 2) * (1 if end > start else -1) if pointed else 0
    middle = base + height / 2
    return [
        (start, base),
        (end - point, base),
        (end, middle),
        (end - point, base + height),
        (start, base + height),
    ]


def _style_axes(ax, left, right, xaxis):
    # The axes of a genome map: positions along the bottom, from left to right, if xaxis
    from matplotlib.ticker import EngFormatter

    ax.set_xlim(left, right)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_position(("outward", 6))  # (a little below the genomes, and any marks)
    ax.xaxis.set_major_formatter(EngFormatter(unit="b"))
    # (set either way, in case the axes are reused; tick_params, rather than removing the
    # ticks, as the axis may be shared)
    ax.spines["bottom"].set_visible(xaxis)
    ax.tick_params(axis="x", bottom=xaxis, labelbottom=xaxis)
    ax.set_xlabel("position" if xaxis else "")


def _add_legend(ax, handles):
    # A legend of the handles (if any), to the right of the plot
    if handles:
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1, 1), frameon=False, handler_map=_handler_map())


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
    mark = Line2D([middle, middle], [bottom - 0.1 * height, bottom + 1.1 * height], color=handle.colour, linewidth=1)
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


def plot_homology(
    gig, u, v, *, mode="all", u_chromosome=0, v_chromosome=0, time_cutoff=None, ax=None, cmap="viridis", linewidth=3
):
    """
    Plot the homology between a chromosome of genome ``u`` and a chromosome of genome
    ``v`` as a *homology plot* (akin to a dot plot, which shows the similarity of two
    sequences, rather than their homology by descent): each homologous segment is a line
    from its start to its end, at
    its position in ``u`` (horizontally) and in ``v`` (vertically), coloured by its time to
    the most recent common ancestor (TMRCA). By default, all the homology is shown (found
    with :meth:`~giglib.Graph.find_homology`, with ``mode="all"``), including that older
    than a more recent common ancestor of other positions. If everything is ultimately
    homologous (e.g. descends from a single ancestral position), that can be too much, and
    ``mode="closest_homologues"`` shows only the closest homology of each position.
    Allelic homology is a diagonal line, with a
    recent TMRCA; copies (e.g. of a TE, or of a copy-number variant) are lines off the
    diagonal, coloured by the age of the duplication; and reversed homology (e.g. an
    inversion) runs from top left to bottom right. With the default colour map, recent
    homology is dark blue and older homology lighter, up to yellow; places with no
    homology are left white, as if their TMRCA were infinite. If ``u`` and ``v`` are the same
    genome, the plot shows its paralogous homology (e.g. between the copies of a duplicated
    region), symmetric about the diagonal, which is each position's homology with itself.
    See :ref:`sec_design_homology`.

    This needs matplotlib, which is not a requirement of giglib itself.

    :param giglib.Graph gig: The GIG
    :param int u: The first genome (node ID)
    :param int v: The second genome (node ID)
    :param str mode: Which homology to show: the ``mode`` of
        :meth:`~giglib.Graph.find_homology` (default ``"all"``)
    :param int u_chromosome: The chromosome of ``u`` (default 0)
    :param int v_chromosome: The chromosome of ``v`` (default 0)
    :param float time_cutoff: If given, only show homology with a TMRCA at most this old
        (when everything is ultimately homologous, this hides ancient homology, and limits
        the work done)
    :param ax: The matplotlib axes to draw on (default: a new figure)
    :param str cmap: The matplotlib colour map for the TMRCA (default ``"viridis"``, so
        that more recent homology is darker)
    :param float linewidth: The width of the lines
    :return: The axes
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    homology = gig.find_homology(
        u, v, mode=mode, u_chromosome=u_chromosome, v_chromosome=v_chromosome, time_cutoff=time_cutoff
    )
    node_times = gig.tables.nodes.time
    # Draw older homology first, so that more recent homology is drawn on top of it
    homology.sort(key=lambda h: -node_times[h.mrca])
    lines = [[(h.u.left, h.v.left), (h.u.right, h.v.right)] for h in homology]
    times = [node_times[h.mrca] for h in homology]
    if u == v and u_chromosome == v_chromosome and (time_cutoff is None or node_times[u] <= time_cutoff):
        # A genome against itself: each position is trivially homologous to itself (with
        # the genome as the MRCA), which find_homology leaves out, so add the diagonal
        length = gig.sequence_length(u, chromosome=u_chromosome)
        lines.append([(0, 0), (length, length)])
        times.append(node_times[u])
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    collection = LineCollection(lines, array=np.array(times), cmap=cmap, linewidths=linewidth)
    ax.add_collection(collection)
    # The axes cover every plotted end (in v, both ends, as a segment may be reversed), and
    # the known length of each genome
    u_ends = [x for h in homology for x in (h.u.left, h.u.right)]
    v_ends = [y for h in homology for y in (h.v.left, h.v.right)]
    ax.set_xlim(0, max([*u_ends, gig.sequence_length(u, chromosome=u_chromosome)]) or 1)
    ax.set_ylim(0, max([*v_ends, gig.sequence_length(v, chromosome=v_chromosome)]) or 1)
    ax.set_aspect("equal")
    ax.set_xlabel(f"position in genome {u}")
    ax.set_ylabel(f"position in genome {v}")
    ax.figure.colorbar(collection, ax=ax, label="TMRCA", shrink=0.8)
    return ax


def plot_homology_matrix(
    gig, u, v, *, mode="all", u_chromosome=0, v_chromosome=0, time_cutoff=None, ax=None, cmap="viridis"
):
    """
    Plot the homology between a chromosome of genome ``u`` and a chromosome of genome ``v``
    as a matrix, with a cell for each pair of positions (``u`` horizontally, ``v``
    vertically), coloured by the time to the most recent common ancestor (TMRCA) of the
    pair, and left white if they aren't homologous. Unlike :func:`plot_homology`, which draws a line
    for each homologous segment, this shows every pair of positions, so homology at
    different levels shows as nested blocks: e.g. recent allelic homology along the
    diagonal, within blocks of older homology between copies made in earlier ancestors.
    This is clearest when much of the homology is shared through old copies (e.g. when
    everything descends from a single ancestral position), so by default all the homology
    is shown (``mode="all"``). If ``u`` and ``v`` are the same genome, the diagonal is each
    position's homology with itself, as in :func:`plot_homology`. A matrix has a cell for every pair
    of positions, so this is only practical for genomes of up to a few thousand positions.

    This needs matplotlib, which is not a requirement of giglib itself.

    :param giglib.Graph gig: The GIG
    :param int u: The first genome (node ID)
    :param int v: The second genome (node ID)
    :param str mode: Which homology to show: the ``mode`` of
        :meth:`~giglib.Graph.find_homology` (default ``"all"``)
    :param int u_chromosome: The chromosome of ``u`` (default 0)
    :param int v_chromosome: The chromosome of ``v`` (default 0)
    :param float time_cutoff: If given, only show homology with a TMRCA at most this old
    :param ax: The matplotlib axes to draw on (default: a new figure)
    :param str cmap: The matplotlib colour map for the TMRCA (default ``"viridis"``, so
        that more recent homology is darker)
    :return: The axes
    """
    import matplotlib.pyplot as plt

    homology = gig.find_homology(
        u, v, mode=mode, u_chromosome=u_chromosome, v_chromosome=v_chromosome, time_cutoff=time_cutoff
    )
    node_times = gig.tables.nodes.time
    v_length = gig.sequence_length(v, chromosome=v_chromosome)
    tmrca = np.full((v_length, gig.sequence_length(u, chromosome=u_chromosome)), np.nan)
    for h in homology:
        for x in range(h.u.left, h.u.right):
            y = h.map.position(x)
            tmrca[y, x] = np.fmin(tmrca[y, x], node_times[h.mrca])  # the most recent, if reported twice
    if u == v and u_chromosome == v_chromosome and (time_cutoff is None or node_times[u] <= time_cutoff):
        # Each position's trivial homology with itself, which find_homology leaves out
        np.fill_diagonal(tmrca, node_times[u])
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    image = ax.imshow(tmrca, origin="lower", cmap=cmap, interpolation="nearest")
    ax.set_xlabel(f"position in genome {u}")
    ax.set_ylabel(f"position in genome {v}")
    ax.figure.colorbar(image, ax=ax, label="TMRCA", shrink=0.8)
    return ax
