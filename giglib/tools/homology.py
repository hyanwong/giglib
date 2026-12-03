"""
Tools for the homology between two genomes in a GIG, as described in
:ref:`sec_design_homology`. Homology is defined by shared ancestry in the graph, without
any reference: two positions are homologous if they trace back to the same position in a
common ancestor. The homology itself is found by :meth:`giglib.Tables.find_homology`
(see :ref:`sec_usage_homology`); this module adds:

- :func:`homology_blocks`: the homology, as blocks, each a maximal interval with a single
  map from one genome to the other (merging adjacent homology with different common
  ancestors but the same map);
- :func:`chains`: joining blocks into chains that are colinear, separated by small gaps
  (e.g. at microsatellites whose lengths differ), as a heuristic for allelic homology;
- :func:`longest_paths`: for each block, the length of the longest chain through it (the
  stretch of one genome that it spans);
- :func:`random_homologous_positions`: a random pair of homologous positions, e.g. for
  placing a crossover;
- :func:`plot`: a dot plot of the homology between two genomes, coloured by the time to
  the most recent common ancestor;
- :func:`plot_matrix`: the same as a matrix, with a cell for each pair of positions, which
  shows homology at different levels as nested blocks.

This module is experimental: see :ref:`sec_tools`. It provides *mechanism* (finding
homology, and chaining it), not *policy* (e.g. where crossovers are allowed), which is up
to the simulators that use it. Discussion: :issue:`202`.
"""

import bisect
import collections

from giglib import Position, PositionMap


class Block(collections.namedtuple("Block", "u_left, u_right, u_chromosome, v_left, v_right, v_chromosome")):
    """
    A homology block: a maximal interval ``[u_left, u_right)`` of a chromosome of genome
    ``u`` that is homologous to the interval of a chromosome of genome ``v`` with ends
    ``(v_left, v_right)``, through a single :class:`~giglib.PositionMap`. If the block is
    reversed (e.g. through an inversion), ``v_left > v_right``, as for the parent interval
    of an inverted iedge.
    """

    __slots__ = ()

    @property
    def map(self):
        """
        The :class:`~giglib.PositionMap` from positions in ``u`` to homologous positions
        in ``v``
        """
        return PositionMap.from_intervals((self.u_left, self.u_right), (self.v_left, self.v_right))

    @property
    def length(self):
        return self.u_right - self.u_left

    @property
    def is_reversed(self):
        return self.v_left > self.v_right


def homology_blocks(tables, u, v, *, u_chromosome=0, v_chromosome=0):
    """
    Return the homology blocks between a chromosome of genome ``u`` and a chromosome of
    genome ``v``, sorted by their position in ``u``. Homology is found with
    :meth:`~giglib.Tables.find_homology` (in its default mode), and adjacent regions of
    ``u`` whose homology in ``v`` has the same map (e.g. through different common
    ancestors) are merged into a single block. A region of ``u`` can be in several blocks, if it is
    homologous to several regions of ``v`` (e.g. copies of a duplicated region).

    :param giglib.Tables tables: The tables (which need the flags required by
        :meth:`~giglib.Tables.find_homology`)
    :param int u: The first genome (node ID)
    :param int v: The second genome (node ID)
    :param int u_chromosome: The chromosome of ``u`` (default 0)
    :param int v_chromosome: The chromosome of ``v`` (default 0)
    :return: A list of :class:`Block` objects
    :rtype: list(Block)
    """
    homology = tables.find_homology(u, v, u_chromosome=u_chromosome, v_chromosome=v_chromosome)
    pieces = {(h.u.left, h.u.right, h.v.left, h.v.right) for h in homology}
    blocks = []
    # The indexes of the blocks (in order) that end at each position of u, with each map,
    # so that a piece can be merged with the first block that it continues
    ending = collections.defaultdict(list)
    for u_left, u_right, v_left, v_right in sorted(pieces):
        block = Block(u_left, u_right, u_chromosome, v_left, v_right, v_chromosome)
        block_map = block.map
        continued = ending.get((u_left, block_map))
        if continued:
            # Merge with the first block that ends where this one starts, with the same map
            i = continued.pop(0)
            blocks[i] = blocks[i]._replace(u_right=u_right, v_right=v_right)
        else:
            i = len(blocks)
            blocks.append(block)
        bisect.insort(ending[(u_right, block_map)], i)
    blocks.sort()
    return blocks


def _trim_start(block, trim):
    """
    Return the block without its first ``trim`` positions (in both genomes)
    """
    sign = -1 if block.is_reversed else 1
    return block._replace(u_left=block.u_left + trim, v_left=block.v_left + sign * trim)


def _start(block, length):
    """
    Return the first ``length`` positions of the block (in both genomes)
    """
    sign = -1 if block.is_reversed else 1
    return block._replace(u_right=block.u_left + length, v_right=block.v_left + sign * length)


def _trim_to_follow(before, after, max_gap):
    """
    If block ``after`` can follow block ``before`` in a chain, return the number of
    positions to trim from the start of ``after`` (where it overlaps ``before`` in either
    genome), otherwise None. ``after`` can follow ``before`` if they are on the same
    chromosomes, in the same orientation, and (once trimmed) ``after`` starts after
    ``before`` ends, by at most ``max_gap`` positions, in both genomes (in the direction of
    the blocks, in ``v``), with something left of ``after``.
    """
    if (before.u_chromosome, before.v_chromosome, before.is_reversed) != (
        after.u_chromosome,
        after.v_chromosome,
        after.is_reversed,
    ):
        return None
    u_gap = after.u_left - before.u_right
    v_gap = before.v_right - after.v_left if before.is_reversed else after.v_left - before.v_right
    trim = max(0, -u_gap, -v_gap)
    if trim >= after.length or u_gap + trim > max_gap or v_gap + trim > max_gap:
        return None
    return trim


def chains(blocks, *, max_gap):
    """
    Join homology blocks into chains: series of blocks that are in the same order in both
    genomes, in the same orientation, on the same chromosomes, and separated by gaps of at
    most ``max_gap`` positions in each genome (see :ref:`sec_design_homology`). Where a
    block overlaps the previous one in a chain (in either genome), its start is trimmed,
    as in the chaining of genome alignments: e.g. near a copy-number variant, where the
    homology of one copy continues into the region after it.

    Chains are found greedily: first the chain with the most homology (the total length
    of its blocks), then the chain with the most homology among the remaining homology,
    and so on, so that every position of every block is in exactly one chain (the parts
    trimmed from a block remain, to be used by other chains).

    :param list(Block) blocks: The blocks, e.g. from :func:`homology_blocks`
    :param int max_gap: The maximum gap between consecutive blocks in a chain
    :return: A list of chains, each a list of blocks in order, starting with the chain
        with the most homology
    :rtype: list(list(Block))
    """
    # Each block (including the parts trimmed from blocks, which are added as chains are
    # taken) has an ID, its index in ``pool``. Whether a block can follow another, and how
    # much it is then trimmed, depends only on the two blocks, so is found once for each
    # pair, not again for each chain
    pool = list(blocks)
    remaining = set(range(len(pool)))
    links = {k: [] for k in remaining}  # block ID: [(ID of a block it can follow, trim), ...]
    _add_links(pool, links, max_gap)
    result = []
    while remaining:
        # Blocks are ordered by where they end in u (then by ID): a block can only follow
        # one that ends before it does, so every possible predecessor of a block comes first
        order = sorted(remaining, key=lambda k: (_end_order(pool[k]), k))
        position = {k: n for n, k in enumerate(order)}
        # For each block, the most homology in a chain ending with it, the block before it
        # in that chain, and how much of it was trimmed to follow that block
        best, previous, trims = {}, {}, {}
        for i in order:
            best[i], previous[i], trims[i] = pool[i].length, None, 0
            candidates = sorted((link for link in links[i] if link[0] in remaining), key=lambda link: position[link[0]])
            for j, trim in candidates:
                if best[j] + pool[i].length - trim > best[i]:
                    best[i], previous[i], trims[i] = best[j] + pool[i].length - trim, j, trim
        i = max(order, key=lambda k: best[k])
        chain = []
        while i is not None:
            chain.append(i)
            i = previous[i]
        chain.reverse()
        result.append([_trim_start(pool[k], trims[k]) for k in chain])
        remaining -= set(chain)
        # The parts trimmed from the starts of blocks remain, for other chains
        for k in chain:
            if trims[k] > 0:
                new = len(pool)
                pool.append(_start(pool[k], trims[k]))
                links[new] = []
                for other in remaining:
                    trim = _trim_to_follow(pool[other], pool[new], max_gap)
                    if trim is not None:
                        links[new].append((other, trim))
                    trim = _trim_to_follow(pool[new], pool[other], max_gap)
                    if trim is not None:
                        links[other].append((new, trim))
                remaining.add(new)
    return result


def longest_paths(blocks, *, max_gap):
    """
    For each block, the length of the longest chain through it: a series of blocks linked
    as in :func:`chains` (in the same order and orientation in both genomes, on the same
    chromosomes, with gaps of at most ``max_gap``). A chain's length is the stretch of
    ``u`` that it spans, from the start of its first block to the end of its last,
    including the gaps between blocks (which are limited in both genomes, but only
    measured in ``u``). So what lies in a gap doesn't matter, and a walk along a chain can
    skip over it (see :ref:`sec_design_finding_homology`). Unlike :func:`chains`, which
    divides the blocks greedily into chains, every chain through a block counts, so the
    result for a block depends only on the blocks it can be linked to, directly or through
    others, not on which chains other blocks are put in (see
    :ref:`sec_design_recombination_sampling`).
    It is found in one pass along the links in each direction, so in a time that grows
    with the number of links, rather than with the number of chains times the number of
    blocks.

    Where blocks overlap, the path through a block can be shorter than its greedy chain:
    a block is only ever trimmed at its start, to follow another, but :func:`chains` also
    keeps the part trimmed from a block as a piece of its own, which another block can
    follow, as if the block were cut short at its end (see :issue:`313`).

    :param list(Block) blocks: The blocks, e.g. from :func:`homology_blocks`
    :param int max_gap: The maximum gap between consecutive blocks in a chain
    :return: The length of the longest chain through each block (the stretch of ``u``
        it spans), in the order of ``blocks``
    :rtype: list(int)
    """
    links = {k: [] for k in range(len(blocks))}  # block: [(a block it can follow, trim), ...]
    _add_links(blocks, links, max_gap)
    # Blocks ordered by where they end in u: a block can only follow one that ends before
    # it does, so every block comes after all those it can follow
    order = sorted(range(len(blocks)), key=lambda k: _end_order(blocks[k]))
    # The earliest start in u of a chain ending with each block, and the latest end of a
    # chain starting with it. Trimming a block to follow another doesn't change where the
    # chain starts or ends, so the trims aren't needed
    start = {}
    for i in order:
        start[i] = min([blocks[i].u_left, *(start[j] for j, _ in links[i])])
    end = {i: blocks[i].u_right for i in order}
    for i in reversed(order):
        for j, _ in links[i]:  # j can come before i
            end[j] = max(end[j], end[i])
    return [end[k] - start[k] for k in range(len(blocks))]


def _add_links(pool, links, max_gap):
    """
    Add to ``links`` the blocks of ``pool`` that each block can follow in a chain, with how
    much it is trimmed to do so. Only a block on the same chromosome of u that ends at most
    ``max_gap`` positions before another starts (or within it) can come before it, so only
    those are compared
    """
    order = sorted(range(len(pool)), key=lambda k: _end_order(pool[k]))
    ends = [(pool[k].u_chromosome, pool[k].u_right) for k in order]
    for n, i in enumerate(order):
        after = pool[i]
        first = bisect.bisect_left(ends, (after.u_chromosome, after.u_left - max_gap), 0, n)
        for j in order[first:n]:
            trim = _trim_to_follow(pool[j], after, max_gap)
            if trim is not None:
                links[i].append((j, trim))


def _end_order(block):
    return (block.u_chromosome, block.u_right, block.u_left, block.v_chromosome, block.v_left, block.v_right)


def chain_length(chain):
    """
    The amount of homology in a chain: the total length of its blocks
    """
    return sum(block.length for block in chain)


HomologousPositions = collections.namedtuple("HomologousPositions", "u, v, opposite_orientations")
HomologousPositions.__doc__ = """
A pair of homologous positions, as returned by :func:`random_homologous_positions`: ``u``
and ``v`` are :class:`~giglib.Position` tuples, and ``opposite_orientations`` is whether
one is reversed relative to the other (a property of the pair, not of either position).
"""


def random_homologous_positions(homology, rng):
    """
    Choose a pair of homologous positions at random, e.g. to place a crossover. A
    position of the common ancestors is chosen uniformly from the segments of homology
    (each segment of a common ancestor counting once, however many copies of it there are
    in ``u`` and ``v``), and then, if it has several copies in ``u`` or in ``v`` (e.g. through
    a duplication), one of each at random. How to choose the position is a policy of the
    simulator, so other simulators may choose differently.

    .. note::
        Adjacent segments are not merged, so if this is used to locate a breakpoint, the
        choice of whether to place the breakpoint to the left or right of the returned
        positions is left to the user.

    :param list(giglib.Homology) homology: The homology, as returned by
        :meth:`~giglib.Tables.find_homology` in its default mode, ``"first_mrca"``. (In
        that mode, every copy in ``u`` of a segment of a common ancestor is homologous,
        through it, to every copy in ``v``, and the segments of each common ancestor don't
        overlap. Neither is true in mode ``"all"``, in which some pairs of copies have a
        more recent common ancestor.)
    :param rng: A numpy random number generator, e.g. made by
        ``numpy.random.default_rng()``
    :raises ValueError: If ``homology`` isn't of this form
    :rtype: HomologousPositions
    """
    # Group the homology by segment of a common ancestor, in the order they first appear,
    # with the ends of the segments in u and v that correspond to the ends of the
    # ancestral segment, in order (so they may be reversed relative to it)
    groups = {}
    num_records = collections.Counter()
    for h in homology:
        mrca_ends, u_ends, v_ends = h.mrca_segment[:2], h.u[:2], h.v[:2]
        if mrca_ends[0] > mrca_ends[1]:
            mrca_ends, u_ends, v_ends = mrca_ends[::-1], u_ends[::-1], v_ends[::-1]
        key = (h.mrca, *mrca_ends, h.mrca_segment.chromosome)
        # The copies in u and in v, as dicts used as sets that keep their order
        u_copies, v_copies = groups.setdefault(key, ({}, {}))
        u_copies[(*u_ends, h.u.chromosome)] = None
        v_copies[(*v_ends, h.v.chromosome)] = None
        num_records[key] += 1
    # Check that each ancestral segment pairs every copy in u with every copy in v, and
    # that the segments of each common ancestor don't overlap
    previous_end = {}
    for mrca, left, right, chromosome in sorted(groups, key=lambda k: (k[0], k[3], k[1])):
        u_copies, v_copies = groups[(mrca, left, right, chromosome)]
        if num_records[(mrca, left, right, chromosome)] != len(u_copies) * len(v_copies):
            raise ValueError("The homology must be found with mode 'first_mrca'")
        if left < previous_end.get((mrca, chromosome), left):
            raise ValueError("The homology must be found with mode 'first_mrca'")
        previous_end[(mrca, chromosome)] = right
    total_length = sum(right - left for _, left, right, _ in groups)
    loc = rng.integers(total_length)
    for (_, left, right, _), (u_copies, v_copies) in groups.items():
        if loc < right - left:
            u_copies, v_copies = list(u_copies), list(v_copies)
            u_copy = u_copies[0] if len(u_copies) == 1 else u_copies[rng.integers(len(u_copies))]
            v_copy = v_copies[0] if len(v_copies) == 1 else v_copies[rng.integers(len(v_copies))]
            to_u = PositionMap.from_intervals((left, right), u_copy[:2])
            to_v = PositionMap.from_intervals((left, right), v_copy[:2])
            position = left + int(loc)
            return HomologousPositions(
                Position(to_u.position(position), u_copy[2]),
                Position(to_v.position(position), v_copy[2]),
                to_u.is_reversing != to_v.is_reversing,
            )
        loc -= right - left


def plot(
    tables, u, v, *, mode="all", u_chromosome=0, v_chromosome=0, time_cutoff=None, ax=None, cmap="viridis", linewidth=3
):
    """
    Plot the homology between a chromosome of genome ``u`` and a chromosome of genome
    ``v`` as a dot plot: each homologous segment is a line from its start to its end, at
    its position in ``u`` (horizontally) and in ``v`` (vertically), coloured by its time to
    the most recent common ancestor (TMRCA). By default, all the homology is shown (found
    with :meth:`~giglib.Tables.find_homology`, with ``mode="all"``), including that older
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

    :param giglib.Tables tables: The tables (which need the flags required by
        :meth:`~giglib.Tables.find_homology`)
    :param int u: The first genome (node ID)
    :param int v: The second genome (node ID)
    :param str mode: Which homology to show: the ``mode`` of
        :meth:`~giglib.Tables.find_homology` (default ``"all"``)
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
    import numpy as np
    from matplotlib.collections import LineCollection

    homology = tables.find_homology(
        u, v, mode=mode, u_chromosome=u_chromosome, v_chromosome=v_chromosome, time_cutoff=time_cutoff
    )
    node_times = tables.nodes.time
    # Draw older homology first, so that more recent homology is drawn on top of it
    homology.sort(key=lambda h: -node_times[h.mrca])
    lines = [[(h.u.left, h.v.left), (h.u.right, h.v.right)] for h in homology]
    times = [node_times[h.mrca] for h in homology]
    if u == v and u_chromosome == v_chromosome and (time_cutoff is None or node_times[u] <= time_cutoff):
        # A genome against itself: each position is trivially homologous to itself (with
        # the genome as the MRCA), which find_homology leaves out, so add the diagonal
        length = _known_length(tables, u, u_chromosome)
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
    ax.set_xlim(0, max([*u_ends, _known_length(tables, u, u_chromosome)]) or 1)
    ax.set_ylim(0, max([*v_ends, _known_length(tables, v, v_chromosome)]) or 1)
    ax.set_aspect("equal")
    ax.set_xlabel(f"position in genome {u}")
    ax.set_ylabel(f"position in genome {v}")
    ax.figure.colorbar(collection, ax=ax, label="TMRCA", shrink=0.8)
    return ax


def plot_matrix(tables, u, v, *, mode="all", u_chromosome=0, v_chromosome=0, time_cutoff=None, ax=None, cmap="viridis"):
    """
    Plot the homology between a chromosome of genome ``u`` and a chromosome of genome ``v``
    as a matrix, with a cell for each pair of positions (``u`` horizontally, ``v``
    vertically), coloured by the time to the most recent common ancestor (TMRCA) of the
    pair, and left white if they aren't homologous. Unlike :func:`plot`, which draws a line
    for each homologous segment, this shows every pair of positions, so homology at
    different levels shows as nested blocks: e.g. recent allelic homology along the
    diagonal, within blocks of older homology between copies made in earlier ancestors.
    This is clearest when much of the homology is shared through old copies (e.g. when
    everything descends from a single ancestral position), so by default all the homology
    is shown (``mode="all"``). If ``u`` and ``v`` are the same genome, the diagonal is each
    position's homology with itself, as in :func:`plot`. A matrix has a cell for every pair
    of positions, so this is only practical for genomes of up to a few thousand positions.

    This needs matplotlib, which is not a requirement of giglib itself.

    :param giglib.Tables tables: The tables (which need the flags required by
        :meth:`~giglib.Tables.find_homology`)
    :param int u: The first genome (node ID)
    :param int v: The second genome (node ID)
    :param str mode: Which homology to show: the ``mode`` of
        :meth:`~giglib.Tables.find_homology` (default ``"all"``)
    :param int u_chromosome: The chromosome of ``u`` (default 0)
    :param int v_chromosome: The chromosome of ``v`` (default 0)
    :param float time_cutoff: If given, only show homology with a TMRCA at most this old
    :param ax: The matplotlib axes to draw on (default: a new figure)
    :param str cmap: The matplotlib colour map for the TMRCA (default ``"viridis"``, so
        that more recent homology is darker)
    :return: The axes
    """
    import matplotlib.pyplot as plt
    import numpy as np

    homology = tables.find_homology(
        u, v, mode=mode, u_chromosome=u_chromosome, v_chromosome=v_chromosome, time_cutoff=time_cutoff
    )
    node_times = tables.nodes.time
    tmrca = np.full((_known_length(tables, v, v_chromosome), _known_length(tables, u, u_chromosome)), np.nan)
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


def _known_length(tables, u, chromosome):
    """
    The known length of a chromosome of ``u``, as for :meth:`giglib.Graph.sequence_length`:
    the furthest position given by the iedges above and below ``u``, and the mutations above
    it (0 if none). This is found from the tables, which (unlike a Graph) don't index the
    iedges by parent, and needs no validity flags beyond those of
    :meth:`~giglib.Tables.find_homology`, so it scans the columns: fine for a plot.
    """
    import numpy as np

    iedges, mutations = tables.iedges, tables.mutations
    above = (iedges.child == u) & (iedges.child_chromosome == chromosome)
    ends = [0, *iedges.child_right[above].tolist()]
    below = (iedges.parent == u) & (iedges.parent_chromosome == chromosome)
    ends.extend(np.maximum(iedges.parent_left[below], iedges.parent_right[below]).tolist())
    mutated = (mutations.node == u) & (mutations.chromosome == chromosome)
    ends.extend((mutations.position[mutated] + 1).tolist())
    return int(max(ends))
