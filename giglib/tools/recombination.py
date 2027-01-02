"""
Rules for placing crossovers between two genomes, using their homology, shared by the
simulators in :mod:`giglib.tools.simulation`. These are *policy* (choices that depend on the
biology being modelled, see :ref:`sec_design_recombination`), built on the *mechanism* of
finding homology (:mod:`giglib.tools.homology`), so a simulator can use them, or choose its
own.

- :func:`allowed_crossovers`: where a crossover between two genomes is allowed: within long
  chains of homology (as a stand-in for allelic homology), in the same orientation in both
  genomes, and outside excluded regions (e.g. centromeres).
- :func:`random_crossover`: choose one of the allowed crossovers: a break uniformly, then one
  of its allowed offsets.
- :func:`sample_crossover`: choose a crossover by proposing breaks and checking the
  homology near each, rather than finding all the homology (see
  :ref:`sec_design_recombination_stabbing`).
- :class:`RecombinationRates`: the rates of breaks, from recombination maps stored on *map
  nodes* and found by tracing (see :ref:`sec_design_recombination_map_nodes`), so that
  crossovers can be placed in proportion to them, rather than uniformly.
- :func:`flag_lineage_ends`: flag the nodes where lineages end as map nodes, as
  :class:`RecombinationRates` needs.
"""

import math
import numbers

import numpy as np

from giglib import Segment, intervals
from giglib.constants import Const, ValidityFlags
from giglib.tools import homology


def allowed_crossovers(
    tables, u, v, *, min_chain_length, max_gap, u_excluded=(), v_excluded=(), rates=None, chromosome=0
):
    """
    Where a crossover between a chromosome of a genome ``u`` and the same chromosome of a
    genome ``v`` is allowed, as stretches of ``u``, each with the offset to the corresponding positions of
    ``v``. A crossover can break ``u`` between any two adjacent positions of a stretch, and
    ``v`` between the corresponding two positions (adding the offset), so a break is always
    strictly inside both genomes. The rules are:

    - **Long chains of homology:** only in a homology block between ``u`` and ``v`` through
      which passes some chain of blocks, separated by gaps of at most ``max_gap`` in each
      genome, that spans at least ``min_chain_length`` positions of ``u`` (see
      :func:`~giglib.tools.homology.longest_paths`). Long chains are a stand-in for allelic
      homology (see :ref:`sec_design_homology`).
    - **The same orientation:** not in a block that is reversed in ``v`` relative to ``u``
      (so crossovers are suppressed within heterozygous inversions).
    - **Outside excluded regions:** not in any of the intervals ``u_excluded`` of ``u``, or
      ``v_excluded`` of ``v`` (each a list of ``(left, right)`` tuples in that genome's
      coordinates), e.g. microsatellites or centromeres.
    - **With a non-zero rate** (with ``rates``): not at a break of ``u`` whose rate is zero
      (e.g. in a centromere). Homology is only found for the stretches of ``u`` between such
      breaks, so chains are measured within them, and are cut by a region of rate zero. This
      avoids finding homology where no crossover can be placed, which can be costly, e.g.
      between the many copies of a centromere's repeat unit.

    :param giglib.Tables tables: The tables (which need the flags required by
        :meth:`~giglib.Tables.find_homology`)
    :param int u: The first genome (node ID)
    :param int v: The second genome (node ID)
    :param int min_chain_length: The shortest chain of homology in which a crossover can be
        placed, as the number of positions of ``u`` it spans
    :param int max_gap: The largest gap between consecutive blocks of a chain
    :param list u_excluded: Intervals of ``u`` in which crossovers are not allowed
    :param list v_excluded: Intervals of ``v`` in which crossovers are not allowed
    :param RecombinationRates rates: The rates of the breaks of ``u``, to leave out those
        with rate zero (default: None, for no breaks left out by rate)
    :param int chromosome: The chromosome of ``u`` and ``v`` (default 0)
    :return: A list of ``(left, right, offset)`` tuples, in the order of the blocks (by
        their position in ``u``)
    :rtype: list(tuple)
    """
    # Sorted once, so that each block is only compared with the excluded regions that
    # overlap it (found by bisection), rather than all of them
    u_excluded = intervals.normalise(u_excluded)
    v_excluded = intervals.normalise(v_excluded)
    allowed = []
    for u_left, u_right in _nonzero_rate_stretches(tables, u, rates, chromosome):
        blocks = homology.homology_blocks(
            tables, u, v, u_chromosome=chromosome, v_chromosome=chromosome, u_left=u_left, u_right=u_right
        )
        for block, length in zip(blocks, homology.longest_paths(blocks, max_gap=max_gap)):
            if length < min_chain_length or block.is_reversed:
                continue
            offset = block.map.offset  # not reversed, so v's position is u's plus the offset
            # The excluded regions of u and of v (in u's coordinates) that overlap the block
            excluded = intervals.overlapping(u_excluded, block.u_left, block.u_right)
            excluded += [
                (left - offset, right - offset)
                for left, right in intervals.overlapping(v_excluded, block.u_left + offset, block.u_right + offset)
            ]
            for left, right in intervals.subtract([(block.u_left, block.u_right)], intervals.normalise(excluded)):
                allowed.append((left, right, offset))
    return allowed


def _nonzero_rate_stretches(tables, u, rates, chromosome):
    """
    The stretches of positions of ``u`` (on ``chromosome``), as ``(left, right)`` tuples in
    order, between which every break has a non-zero rate: all of ``u`` without ``rates``
    """
    if rates is None:
        return [(0, None)]
    u_length = tables.iedges.max_pos_as_child(u, chromosome=chromosome)
    stretches = []
    for left, right, rate in rates._break_rates(u, 1, u_length, {}, chromosome):
        if rate == 0:
            continue
        # Breaks left to right - 1 are between positions left - 1 to right - 1
        if stretches and stretches[-1][1] == left:
            stretches[-1] = (stretches[-1][0], right)
        else:
            stretches.append((left - 1, right))
    return stretches


def random_crossover(allowed, rng, *, rates=None, u=None, chromosome=0):
    """
    Choose a crossover from the allowed breaks, as returned by :func:`allowed_crossovers`
    (a stretch of n positions has n - 1 breaks between them): a break of ``u`` uniformly,
    or, with ``rates``, in proportion to its rate in ``u``, and then one of the offsets
    allowed at that break, uniformly. So a break with several allowed offsets in ``v``
    (e.g. in a region with several copies in ``v``) is no more likely than a break with
    one, as when sampling (:func:`sample_crossover`).

    :param list allowed: The allowed stretches, as ``(left, right, offset)`` tuples
    :param rng: A numpy random number generator, e.g. made by ``numpy.random.default_rng()``
    :param RecombinationRates rates: The rates of the breaks (default: None, for a uniform
        rate)
    :param int u: The genome (node ID) whose breaks the stretches are, needed with ``rates``
    :param int chromosome: The chromosome of ``u`` (default 0)
    :return: The breaks in ``u`` and in ``v`` (each the position after the break), or None
        if no break is allowed (or, with ``rates``, if every allowed break has rate zero)
    :rtype: tuple(int, int)
    """
    if rates is not None:
        if u is None:
            raise ValueError("The genome u is needed to find the rates of its breaks")
        if rates.max_rate == 0:
            return None  # every rate is zero
    runs = []  # (left, right): breaks left to right - 1
    weights = []
    lineages = {}
    for left, right in _allowed_breaks(allowed):
        if rates is None:
            runs.append((left, right))
            weights.append(right - left)
            continue
        for run_left, run_right, rate in rates._break_rates(u, left, right, lineages, chromosome):
            runs.append((run_left, run_right))
            # (relative to the highest rate, so that a weight can't overflow)
            weights.append((run_right - run_left) * (rate / rates.max_rate))
    weights = np.array(weights, dtype=float)
    if weights.sum() == 0:
        return None
    left, right = runs[rng.choice(len(runs), p=weights / weights.sum())]
    u_break = left + int(rng.integers(right - left))
    # The offsets allowed at this break (the breaks of a stretch (left, right) are left + 1
    # to right - 1)
    offsets = sorted({offset for left, right, offset in allowed if left < u_break < right})
    offset = offsets[int(rng.integers(len(offsets)))]
    return u_break, u_break + offset


def _allowed_breaks(allowed):
    """
    The allowed breaks of ``u``, as ``(left, right)`` tuples in order, each for the breaks
    ``left`` to ``right - 1``, merging the breaks of overlapping stretches
    """
    # The breaks of a stretch (left, right) are left + 1 to right - 1
    breaks = sorted((left + 1, right) for left, right, _ in allowed if right - left > 1)
    merged = []
    for left, right in breaks:
        if merged and left <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left, right])
    return [(left, right) for left, right in merged]


def sample_crossover(
    tables,
    u,
    v,
    rng,
    *,
    u_length,
    v_length,
    min_chain_length,
    max_gap,
    u_excluded=(),
    v_excluded=(),
    rates=None,
    max_tries=100,
    chains_cut_by_zero_rate=False,
    chromosome=0,
):
    """
    Choose a crossover between a chromosome of a genome ``u`` and the same chromosome of a
    genome ``v`` by proposing breaks of ``u`` uniformly, and accepting the first that is allowed, checking
    only the homology near each break, found with
    :meth:`~giglib.Tables.find_homology_block` from a guess in proportion to the genomes'
    lengths (see :ref:`sec_design_finding_homology`). The rules are those of
    :func:`allowed_crossovers`, checked locally:

    - **The same orientation, outside excluded regions:** both positions either side of the
      break in ``u`` are in the same block of homology with ``v``, which isn't reversed,
      and neither they nor the corresponding positions of ``v`` are in an excluded region.
    - **A long chain of homology:** searching along the chains from that block, in both
      directions, finds colinear blocks (in the same orientation, and in the same order in
      both genomes, separated by gaps of at most ``max_gap`` in each) that span at least
      ``min_chain_length`` positions of ``u``. As the gaps' contents don't matter, the
      search first looks for the next block at the far end of the largest gap allowed,
      which skips over anything shorter than ``max_gap`` (e.g. a microsatellite) in one
      stab, and only tries other blocks if that one leads nowhere. As the length is
      measured in ``u``, swapping ``u`` and ``v`` can change which crossovers are allowed,
      so which genome is ``u`` is a choice for the caller.

    Two things differ from :func:`allowed_crossovers`. Blocks that overlap in ``v`` (e.g.
    near copy-number variants) aren't followed rather than being trimmed. And where a region of
    ``u`` has several copies in ``v``, the homology used is that of the copy found from the
    guess, which need not be one that :func:`allowed_crossovers` would allow: it finds
    homology in mode ``"first_mrca"``, so if the region's allelic copy in ``v`` meets ``u``
    at a recent ancestor, an older (paralogous) copy isn't homologous to it, but the guess
    can still lead to that copy. This needs the guess to fall in a long enough older copy,
    and didn't happen in simulations with many duplications (see :ref:`sec_design_recombination_stabbing`).

    With ``rates``, breaks are chosen in proportion to their rates in ``u``, by *thinning*:
    each proposed break is also accepted only with probability ``r / r_max``, where ``r``
    is its rate (found by tracing it to a map node, see :class:`RecombinationRates`) and
    ``r_max`` the highest rate of any map. This is checked before the homology, which is
    then found from the same trace of ``u``, so a break rejected by its rate costs a single
    trace. The rates of ``v`` aren't used: where ``u`` and ``v`` have no map node below
    their common ancestor, homologous breaks of the two trace to the same break of the same
    map node, so have the same rate (see :ref:`sec_design_recombination_map_nodes`).

    Each proposal costs about the depth of the graph, whatever the genomes' lengths, but
    after ``max_tries`` breaks are rejected (e.g. if most of ``u`` is excluded, or has a low
    rate), a crossover is chosen from all the allowed ones (with :func:`allowed_crossovers`
    and :func:`random_crossover`, which uses ``rates`` too), which finds all the homology
    between the genomes, so one is found if any is allowed.

    :param giglib.Tables tables: The tables (which need the flags required by
        :meth:`~giglib.Tables.lineage`)
    :param int u: The first genome (node ID)
    :param int v: The second genome (node ID)
    :param rng: A numpy random number generator
    :param int u_length: The length of ``u``
    :param int v_length: The length of ``v``
    :param int min_chain_length: The shortest chain of homology in which a crossover can be
        placed, as the number of positions of ``u`` it spans
    :param int max_gap: The largest gap between consecutive blocks of a chain
    :param list u_excluded: Intervals of ``u`` in which crossovers are not allowed, in
        order and not overlapping (as made by :func:`giglib.intervals.normalise`), so that
        a large set needn't be sorted for each crossover
    :param list v_excluded: Intervals of ``v`` in which crossovers are not allowed, in
        the same form
    :param RecombinationRates rates: The rates of the breaks of ``u`` (default: None, for
        a uniform rate, which needs no tracing to a map node)
    :param int max_tries: How many breaks to propose before choosing from all the allowed
        crossovers (default 100)
    :param bool chains_cut_by_zero_rate: Intended for testing: with ``rates``, measure a
        chain only within the stretch of ``u`` around the break in which every break has a
        non-zero rate, as :func:`allowed_crossovers` does with ``rates``, so that the two
        allow exactly the same crossovers, and sampling can be tested against choosing from
        all the allowed crossovers. This costs extra tracing for each accepted break. If
        False (default, as in simulations), chains are measured through regions of rate
        zero; then a break near such a region (within ``min_chain_length``) can be allowed
        here but not by :func:`allowed_crossovers` with ``rates``. After ``max_tries``,
        the allowed crossovers are found with ``rates`` (cutting chains, which avoids finding
        homology where no break is allowed), and only if none is allowed, found again
        without them
    :param int chromosome: The chromosome of ``u`` and ``v`` (default 0)
    :return: The breaks in ``u`` and in ``v`` (each the position after the break), or None
        if no break is allowed
    :rtype: tuple(int, int)
    """
    # Each genome needs two positions to have a break between them
    if u_length > 1 and v_length > 1:
        # The lineages last traced from u and v, so that each stab only traces the part of
        # them that differs from the last (most, when walking along a chain)
        lineages = {}
        for _ in range(max_tries):
            u_break = int(rng.integers(1, u_length))
            # With rates, the break is accepted only if its rate is above this (thinning)
            threshold = None if rates is None else rng.random() * rates.max_rate
            v_break = _allowed_break(
                tables,
                u,
                v,
                u_break,
                u_length,
                v_length,
                min_chain_length,
                max_gap,
                u_excluded,
                v_excluded,
                rates,
                threshold,
                chains_cut_by_zero_rate,
                lineages,
                chromosome,
            )
            if v_break is not None:
                return u_break, v_break
    params = {"min_chain_length": min_chain_length, "max_gap": max_gap, "u_excluded": u_excluded}
    params.update(v_excluded=v_excluded, chromosome=chromosome)
    allowed = allowed_crossovers(tables, u, v, rates=rates, **params)
    crossover = random_crossover(allowed, rng, rates=rates, u=u, chromosome=chromosome)
    if crossover is None and rates is not None and not chains_cut_by_zero_rate:
        # Chains cut by regions of rate zero may all be too short where chains through
        # them (as measured above) aren't: then find the homology in those regions too
        crossover = random_crossover(
            allowed_crossovers(tables, u, v, **params), rng, rates=rates, u=u, chromosome=chromosome
        )
    return crossover


def _block_at(tables, u, v, x, guess, v_length, lineages, chromosome, return_empty_stretch=False):
    """
    The block of homology containing position ``x`` of ``u``, searched for from ``guess``
    (kept within ``v``), both on ``chromosome``, or None. With ``return_empty_stretch``, a
    tuple of that and, if there is no block, the stretch of ``u`` around ``x`` in which none
    would be found either, searching from a guess moved by the same amount (see
    :meth:`~giglib.Tables.find_homology_block`), as long as the guess stays within ``v``
    """
    kept = min(max(guess, 0), v_length - 1)
    on = {"u_chromosome": chromosome, "v_chromosome": chromosome}
    if not return_empty_stretch:
        return tables.find_homology_block(u, v, x, guess=kept, cache=lineages, **on)
    block, empty = tables.find_homology_block(u, v, x, guess=kept, cache=lineages, return_empty_stretch=True, **on)
    if block is None:
        if kept != guess:
            empty = Segment(x, x + 1, empty.chromosome)  # (the guess doesn't move with x)
        else:
            empty = Segment(max(empty.left, x - guess), min(empty.right, x + v_length - guess), empty.chromosome)
    return block, empty


def _allowed_break(
    tables,
    u,
    v,
    u_break,
    u_length,
    v_length,
    min_chain_length,
    max_gap,
    u_excluded,
    v_excluded,
    rates,
    threshold,
    chains_cut_by_zero_rate,
    lineages,
    chromosome,
):
    """
    If a crossover is allowed at ``u_break`` (between positions ``u_break - 1`` and
    ``u_break`` of ``u``), by the rules of :func:`sample_crossover`, the break in ``v``,
    otherwise None. With ``rates``, it is also only allowed if its rate is above
    ``threshold``.
    """
    if intervals.contains(u_excluded, u_break - 1) or intervals.contains(u_excluded, u_break):
        return None
    # Checked before the homology, which then reuses the trace of u (in lineages)
    if rates is not None and rates._rate(u, u_break, chromosome, lineages) <= threshold:
        return None
    block = _block_at(tables, u, v, u_break, u_break * v_length // u_length, v_length, lineages, chromosome)
    if block is None or block.is_reversed:
        return None
    if block.u.left == u_break:
        # The break is at the start of the block: allowed if the previous block continues
        # with the same map (e.g. through a different ancestor)
        before = _block_at(tables, u, v, u_break - 1, block.map.position(u_break) - 1, v_length, lineages, chromosome)
        if before is None or before.map != block.map:
            return None
    v_break = block.map.position(u_break)
    if not 0 < v_break < v_length:
        return None
    if intervals.contains(v_excluded, v_break - 1) or intervals.contains(v_excluded, v_break):
        return None
    # The stretch of u in which the chain is measured: all of it, or (as allowed_crossovers
    # does with rates) only between the breaks nearest u_break with a rate of zero
    u_bounds = (0, u_length)
    if chains_cut_by_zero_rate and rates is not None:
        u_bounds = _nonzero_rate_bounds(
            rates, u, u_break, u_length, min_chain_length + max_gap + 1, lineages, chromosome
        )
    length = _chain_length(tables, u, v, block, u_bounds, v_length, min_chain_length, max_gap, lineages, chromosome)
    if length < min_chain_length:
        return None
    return v_break


def _nonzero_rate_bounds(rates, u, u_break, u_length, reach, lineages, chromosome):
    """
    The stretch of positions ``(left, right)`` of ``u`` around ``u_break`` (which has a
    non-zero rate) in which every break has a non-zero rate, looking ``reach`` breaks either
    side: as far as the search for a chain through it could look (``min_chain_length``,
    and a gap of up to ``max_gap`` that it could jump)
    """
    left, right = 0, u_length
    window = rates._break_rates(u, max(1, u_break - reach), min(u_length, u_break + reach + 1), lineages, chromosome)
    for run_left, run_right, rate in window:
        if rate != 0:
            continue
        # Breaks run_left to run_right - 1 have rate zero, so the stretch is after
        # position run_right - 2, or before position run_left
        if run_right <= u_break:
            left = max(left, run_right - 1)
        else:
            right = min(right, run_left)
    return left, right


def _chain_length(tables, u, v, block, u_bounds, v_length, enough, max_gap, lineages, chromosome):
    """
    The number of positions of ``u`` spanned by the longest chain of colinear blocks
    through ``block`` (which isn't reversed), within the positions ``u_bounds`` (a
    ``(left, right)`` tuple, the blocks being cut at them), stopping once it is at least
    ``enough``. A chain through ``block`` is a chain to its left joined to one to its
    right, so each side is searched for the furthest it reaches, separately
    """
    start = max(block.u.left, u_bounds[0])
    right = _reach(tables, u, v, block, 1, start + enough, u_bounds, v_length, max_gap, lineages, chromosome)
    left = _reach(tables, u, v, block, -1, right - enough, u_bounds, v_length, max_gap, lineages, chromosome)
    return right - left


def _reach(tables, u, v, block, direction, target, u_bounds, v_length, max_gap, lineages, chromosome):
    """
    The furthest position of ``u`` reached by a chain of colinear blocks from ``block``,
    to the right (``direction`` 1, the end of its last block) or to the left (-1, the
    start of its last block, each cut at ``u_bounds``), stopping once it reaches ``target``. A depth-first search:
    the first block that can follow another may lead nowhere when a different one leads
    further, so each is tried in turn, but each block is followed at most once, as how far
    it reaches doesn't depend on how it was reached
    """

    def end(b):
        return min(b.u.right, u_bounds[1]) if direction == 1 else max(b.u.left, u_bounds[0])

    def further(x, y):
        return x > y if direction == 1 else x < y

    best = end(block)
    seen = {_key(block)}
    stack = [_next_blocks(tables, u, v, block, direction, u_bounds, v_length, max_gap, lineages, chromosome)]
    while stack and further(target, best):
        following = next(stack[-1], None)
        if following is None:
            stack.pop()
            continue
        if _key(following) in seen:
            continue
        seen.add(_key(following))
        if further(end(following), best):
            best = end(following)
        stack.append(
            _next_blocks(tables, u, v, following, direction, u_bounds, v_length, max_gap, lineages, chromosome)
        )
    return best


def _key(block):
    return block.u.left, block.u.right, block.v.left, block.v.right


def _next_blocks(tables, u, v, block, direction, u_bounds, v_length, max_gap, lineages, chromosome):
    """
    The blocks that can come next after ``block`` in a chain, to the right in ``u``
    (``direction`` 1) or to the left (-1): those within ``max_gap`` positions of its end
    in ``u`` that are colinear with it (not reversed, and after it in ``v`` too, within
    ``max_gap``), generated as they are found. What lies in the gap doesn't matter, as a
    chain's length is the stretch of ``u`` it spans, so the block at the far end of the
    largest gap allowed comes first: usually this is just the next block (which is longer
    than ``max_gap``), but it also skips over anything shorter than ``max_gap`` (e.g. a
    microsatellite) in one stab. Then come the others, found by searching the gap from its
    start, skipping blocks that aren't colinear with ``block`` (e.g. a paralogous repeat
    unit, where ``u`` has more units than ``v``), as the longest paths of
    :func:`allowed_crossovers` skip them. (The far block may come again: the caller skips
    blocks it has seen.)
    """
    # The far end of the gap, within the positions u_bounds of u
    far = min(max_gap, u_bounds[1] - 1 - block.u.right if direction == 1 else block.u.left - 1 - u_bounds[0])
    if far < 0:
        return
    following = _block_across(tables, u, v, block, direction, far, v_length, lineages, chromosome)
    if following is not None and _is_next(block, following, direction, max_gap):
        yield following
    gap = 0
    while gap <= far:
        following, empty = _block_across(
            tables, u, v, block, direction, gap, v_length, lineages, chromosome, return_empty_stretch=True
        )
        if following is None:
            # Move past the positions of u where no block would be found either (e.g. the
            # rest of an insertion in u, or of a deletion in v), rather than one at a time
            gap = empty.right - block.u.right if direction == 1 else block.u.left - empty.left
            continue
        if _is_next(block, following, direction, max_gap):
            yield following
        # Move past it (it contains the position stabbed, so this moves on)
        gap = following.u.right - block.u.right if direction == 1 else block.u.left - following.u.left


def _block_across(tables, u, v, block, direction, gap, v_length, lineages, chromosome, return_empty_stretch=False):
    """
    The block containing the position ``gap`` positions beyond the end of ``block`` in
    ``u`` (in ``direction``), searched for from the same offset into ``v``, or None. With
    ``return_empty_stretch``, also the stretch of ``u`` in which no block would be found either, as for
    :func:`_block_at`
    """
    if direction == 1:
        x, guess = block.u.right + gap, block.v.right + gap
    else:
        x, guess = block.u.left - 1 - gap, block.v.left - 1 - gap
    return _block_at(tables, u, v, x, guess, v_length, lineages, chromosome, return_empty_stretch=return_empty_stretch)


def _is_next(block, following, direction, max_gap):
    """
    Whether ``following`` can come next after ``block`` in a chain, in ``direction``
    """
    if direction == 1:
        u_gap, v_gap = following.u.left - block.u.right, following.v.left - block.v.right
    else:
        u_gap, v_gap = block.u.left - following.u.right, block.v.left - following.v.right
    return not following.is_reversed and 0 <= u_gap <= max_gap and 0 <= v_gap <= max_gap


def flag_lineage_ends(tables):
    """
    Flag every node with positions that have no parent (a root, or a node that is a root
    for only part of its genome, e.g. at inserted positions) as a map node
    (:data:`giglib.NODE_HAS_RECOMBINATION_RATE`), so that every lineage ends at one, as
    :class:`RecombinationRates` requires. Their metadata is unchanged, so those with no
    map give lineages that end at them the default rate. A node's positions are taken to
    be those up to the furthest known from its iedges (as a child or as a parent) and
    mutations, on each chromosome. One pass over the iedges and mutations.

    :param giglib.Tables tables: The tables, whose node flags are changed
    :return: The IDs of the nodes flagged (including any that already were)
    :rtype: numpy.ndarray
    """
    # Summing the spans of a node's iedges as a child needs them not to overlap
    tables._require_iedge_flags(ValidityFlags.IEDGES_FOR_CHILD_NONOVERLAPPING, "flag_lineage_ends")
    iedges, mutations, num_nodes = tables.iedges, tables.mutations, len(tables.nodes)
    chromosomes = np.unique(np.concatenate((iedges.child_chromosome, iedges.parent_chromosome, mutations.chromosome)))
    ends = np.zeros(num_nodes, dtype=bool)
    for c in chromosomes.tolist():
        as_child, as_parent = iedges.child_chromosome == c, iedges.parent_chromosome == c
        on_c = mutations.chromosome == c
        # The furthest known position of each node, and how much of it has a parent
        extent = np.zeros(num_nodes, dtype=np.int64)
        np.maximum.at(extent, iedges.child[as_child], iedges.child_right[as_child])
        parent_max = np.maximum(iedges.parent_left, iedges.parent_right)[as_parent]
        np.maximum.at(extent, iedges.parent[as_parent], parent_max)
        np.maximum.at(extent, mutations.node[on_c], mutations.position[on_c] + 1)
        spans = (iedges.child_right - iedges.child_left)[as_child]
        covered = np.bincount(iedges.child[as_child], weights=spans, minlength=num_nodes)
        ends |= covered < extent
    flagged = np.flatnonzero(ends)
    nodes = tables.nodes
    for u in flagged.tolist():
        row = nodes[u]
        if not row.flags & Const.NODE_HAS_RECOMBINATION_RATE:
            nodes[u] = row._replace(flags=row.flags | Const.NODE_HAS_RECOMBINATION_RATE)
    return flagged


class RecombinationRates:
    """
    The recombination rates of the breaks of genomes, found by tracing each break up to the
    nearest *map node* with a map: a node flagged with
    :data:`giglib.NODE_HAS_RECOMBINATION_RATE`, whose metadata has a
    ``"recombination_rate"``, a list with one entry for each of its chromosomes, each
    either a number (the rate of every break of that chromosome) or a map laid out as in
    _msprime_'s ``RateMap``, ``{"position": [...], "rate": [...]}``, in the map node's
    coordinates (see :ref:`sec_design_recombination_map_nodes`). The rate of a break,
    between positions ``b - 1`` and ``b``, is the rate of the base ``b - 1``, so of the map
    at the position that ``b - 1`` traces to.

    A map node with no ``"recombination_rate"`` in its metadata has no map: it marks a node
    where lineages can end (e.g. a root). A trace passes through it, and if it ends there,
    without reaching a map node with a map, the break has ``default_rate``. A trace that
    ends at a node that isn't a map node raises an error, so that every lineage must end
    at one: this catches e.g. the flags of roots being lost.

    The maps are read from the map nodes' metadata the first time they are needed, and
    again if the node table changes (map nodes added since are read as they are needed), so
    a simulator can keep one of these for the whole simulation.

    :param giglib.Tables tables: The tables (which need the flags required by
        :meth:`~giglib.Tables.lineage` to look up a rate)
    :param float default_rate: The rate of a break whose lineage ends at a map node with no
        map, without passing a map node with a map
    """

    def __init__(self, tables, *, default_rate):
        if not (math.isfinite(default_rate) and default_rate >= 0):
            raise ValueError("default_rate must be finite and non-negative")
        self.tables = tables
        self.default_rate = default_rate
        self._default = (np.array([0, math.inf]), np.array([default_rate], dtype=float))
        self._nodes = None  # the node table that the maps were read from
        self._nodes_version = None  # and its version
        self._num_read = 0  # the number of its rows read
        self._maps = {}  # for each map node, a (positions, rates) tuple for each chromosome
        self._max_rate = 0

    def _update(self):
        """
        Read the maps of the map nodes added since the last call, or all of them if the
        node table has changed
        """
        nodes = self.tables.nodes
        if nodes is not self._nodes or nodes._version != self._nodes_version:
            self._nodes, self._nodes_version = nodes, nodes._version
            self._num_read, self._maps, self._max_rate = 0, {}, self.default_rate
        if self._num_read < len(nodes):
            flags = nodes.flags[self._num_read :]
            for u in np.flatnonzero(flags & Const.NODE_HAS_RECOMBINATION_RATE) + self._num_read:
                u = int(u)
                self._maps[u] = _read_maps(u, nodes[u].metadata)  # None if it has no map
                for _, rates in self._maps[u] or []:
                    self._max_rate = max(self._max_rate, float(rates.max()))
            self._num_read = len(nodes)

    @property
    def max_rate(self):
        """
        The highest rate in any map, or the default rate, if that is higher
        """
        self._update()
        return self._max_rate

    def rate(self, u, break_, *, chromosome=0):
        """
        The rate of the break between positions ``break_ - 1`` and ``break_`` of genome
        ``u``: the rate of the base ``break_ - 1``, found by tracing it to the nearest map
        node (which may be ``u`` itself)

        :param int u: The genome (node ID)
        :param int break_: The break, as the position after it (at least 1)
        :param int chromosome: The chromosome of ``u`` (default 0)
        :return: The rate
        :rtype: float
        :raises ValueError: If the position doesn't trace to a map node, or the map node has
            no rate for the chromosome or position it traces to
        """
        if break_ < 1:
            raise ValueError("A break must be after at least one position (at least 1)")
        self._update()
        return self._rate_at(self.tables.lineage(u, break_ - 1, chromosome=chromosome), u)

    def _rate(self, u, break_, chromosome, lineages):
        """
        As :meth:`rate`, without its checks, sharing the traces in ``lineages`` (a cache
        for :meth:`~giglib.Tables._lineage`)
        """
        self._update()
        return self._rate_at(self.tables._lineage(u, break_ - 1, chromosome, lineages), u)

    def _rate_at(self, steps, u):
        step = self._map_step(steps, u)
        positions, rates = self._chromosome_map(step.node, step.chromosome)
        if not 0 <= step.position < positions[-1]:
            raise ValueError(
                f"Position {step.position} of chromosome {step.chromosome} of map node {step.node} "
                "is outside its recombination map"
            )
        return float(rates[np.searchsorted(positions, step.position, side="right") - 1])

    def _map_step(self, steps, u):
        """
        The first step of a lineage (as returned by :meth:`~giglib.Tables.lineage`) that is
        at a map node with a map, or else its last step, if that is at a map node with no
        map (whose rate is the default)
        """
        for step in steps:
            if self._maps.get(step.node) is not None:
                return step
        last = steps[-1]
        if last.node not in self._maps:
            first = steps[0]
            raise ValueError(
                f"Position {first.position} of chromosome {first.chromosome} of genome {u} ends at node "
                f"{last.node}, which isn't a map node (one flagged with NODE_HAS_RECOMBINATION_RATE): "
                "every lineage must end at one"
            )
        return last

    def _parentless_interval(self, node, chromosome, position):
        """
        The interval ``(left, right)`` of ``node``'s positions on ``chromosome`` around
        ``position`` (which has no parent) that have no parent, ``right`` being infinite if
        none after it has one
        """
        iedges = self.tables.iedges
        ids = iedges.ids_for_child(node, chromosome=chromosome)
        lefts, rights = iedges.child_left[ids], iedges.child_right[ids]
        before, after = rights[rights <= position], lefts[lefts > position]
        return (int(before.max()) if len(before) else 0), (int(after.min()) if len(after) else math.inf)

    def _chromosome_map(self, node, chromosome):
        maps = self._maps[node]
        if maps is None:
            return self._default
        if chromosome >= len(maps):
            raise ValueError(f"Map node {node} has no recombination rate for chromosome {chromosome}")
        return maps[chromosome]

    def _break_rates(self, u, left, right, lineages, chromosome=0):
        """
        The rates of the breaks ``left`` to ``right - 1`` of ``u`` (on ``chromosome``), as
        ``(left, right, rate)`` tuples for runs of consecutive breaks, in order
        """
        self._update()
        # The rate of a break b is that of the base b - 1
        return [(a + 1, b + 1, rate) for a, b, rate in self._base_rates(u, left - 1, right - 1, lineages, chromosome)]

    def _base_rates(self, u, left, right, lineages, chromosome=0):
        """
        The rates of the bases ``left`` to ``right - 1`` of ``u`` (on ``chromosome``), as
        ``(left, right, rate)`` tuples for runs of consecutive bases, in order
        """
        runs = []
        x = left
        while x < right:
            step = self._map_step(self.tables._lineage(u, x, chromosome, lineages), u)
            # The bases of u from x that reach the map node through the same iedges
            end = min(step.span.right, right)
            positions, rates = self._chromosome_map(step.node, step.chromosome)
            # The same bases, in the map node (in either order: it may be reversed)
            node_left, node_right = sorted(step.to_node.interval(x, end))
            if self._maps[step.node] is None:
                # The lineage ends at a map node with no map, but only where the node has no
                # parent: other bases that reach it through the same iedges may carry on up
                # (e.g. to a map), so the run ends where the node's parentless interval does
                no_parent_left, no_parent_right = self._parentless_interval(step.node, step.chromosome, step.position)
                node_left, node_right = max(node_left, no_parent_left), min(node_right, no_parent_right)
                end = max(step.to_node.inverse().interval(node_left, node_right))
            if node_left < 0 or node_right > positions[-1]:
                raise ValueError(
                    f"Positions {node_left} to {node_right} of chromosome {step.chromosome} of map node "
                    f"{step.node} are outside its recombination map"
                )
            from_node = step.to_node.inverse()
            pieces = []
            i = np.searchsorted(positions, node_left, side="right") - 1
            while i < len(rates) and positions[i] < node_right:
                piece = (max(positions[i], node_left), min(positions[i + 1], node_right))
                if piece[1] > piece[0]:
                    u_left, u_right = sorted(from_node.interval(*piece))
                    pieces.append((int(u_left), int(u_right), float(rates[i])))
                i += 1
            runs += sorted(pieces)  # in order along u (the map may be reversed)
            x = end
        return runs


def _read_maps(u, metadata):
    """
    The maps of a map node, from its metadata, as ``(positions, rates)`` arrays for each
    chromosome, or None if it has no map. The positions are those of the first base of each run of a single rate (so
    rounded up, if not integers), ending with the end of the map (infinite for a single
    rate).
    """
    if not isinstance(metadata, dict) or "recombination_rate" not in metadata:
        return None  # no map: the default rate, for lineages that end at u
    entries = metadata["recombination_rate"]
    if not isinstance(entries, list):
        raise ValueError(f'The "recombination_rate" of map node {u} must be a list, with an entry for each chromosome')
    return [_read_map(u, chromosome, entry) for chromosome, entry in enumerate(entries)]


def _read_map(u, chromosome, entry):
    where = f"The recombination rate of chromosome {chromosome} of map node {u}"
    if isinstance(entry, numbers.Real) and not isinstance(entry, bool):
        positions, rates = np.array([0, math.inf]), np.array([entry], dtype=float)
    elif isinstance(entry, dict) and set(entry) == {"position", "rate"}:
        positions = np.array(entry["position"], dtype=float)
        rates = np.array(entry["rate"], dtype=float)
        if positions.ndim != 1 or rates.ndim != 1 or len(positions) != len(rates) + 1 or len(rates) == 0:
            raise ValueError(f'{where} must have one more "position" than "rate", and at least one rate')
        if not np.all(np.isfinite(positions)) or positions[0] != 0 or np.any(np.diff(positions) <= 0):
            raise ValueError(f'{where} must have finite "position" values, increasing from 0')
        positions = np.ceil(positions)
    else:
        raise ValueError(f'{where} must be a number, or a dict with a "position" and a "rate" list')
    if not np.all(np.isfinite(rates)) or np.any(rates < 0):
        raise ValueError(f"{where} must be finite and non-negative")
    return positions, rates
