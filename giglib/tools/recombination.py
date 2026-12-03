"""
Rules for placing crossovers between two genomes, using their homology, shared by the
simulators in :mod:`giglib.tools.simulation`. These are *policy* (choices that depend on the
biology being modelled, see :ref:`sec_design_recombination`), built on the *mechanism* of
finding homology (:mod:`giglib.tools.homology`), so a simulator can use them, or choose its
own.

- :func:`allowed_crossovers`: where a crossover between two genomes is allowed: within long
  chains of homology (as a stand-in for allelic homology), in the same orientation in both
  genomes, and outside excluded regions (e.g. microsatellites, or centromeres).
- :func:`random_crossover`: choose one of the allowed places uniformly.
- :func:`sample_crossover`: choose a crossover by proposing breaks and checking the
  homology near each, rather than finding all the homology (see
  :ref:`sec_design_finding_homology`).
"""

import numpy as np

from giglib import intervals
from giglib.tools import homology


def allowed_crossovers(tables, u, v, *, min_chain_length, max_gap, u_excluded=(), v_excluded=()):
    """
    Where a crossover between a genome ``u`` and a genome ``v`` (on chromosome 0) is
    allowed, as stretches of ``u``, each with the offset to the corresponding positions of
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

    :param giglib.Tables tables: The tables (which need the flags required by
        :meth:`~giglib.Tables.find_homology`)
    :param int u: The first genome (node ID)
    :param int v: The second genome (node ID)
    :param int min_chain_length: The shortest chain of homology in which a crossover can be
        placed, as the number of positions of ``u`` it spans
    :param int max_gap: The largest gap between consecutive blocks of a chain
    :param list u_excluded: Intervals of ``u`` in which crossovers are not allowed
    :param list v_excluded: Intervals of ``v`` in which crossovers are not allowed
    :return: A list of ``(left, right, offset)`` tuples, in the order of the blocks (by
        their position in ``u``)
    :rtype: list(tuple)
    """
    blocks = homology.homology_blocks(tables, u, v)
    # Sorted once, so that each block is only compared with the excluded regions that
    # overlap it (found by bisection), rather than all of them
    u_excluded = intervals.normalise(u_excluded)
    v_excluded = intervals.normalise(v_excluded)
    allowed = []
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


def random_crossover(allowed, rng):
    """
    Choose a crossover uniformly from all the allowed breaks, as returned by
    :func:`allowed_crossovers` (a stretch of n positions has n - 1 breaks between them).

    :param list allowed: The allowed stretches, as ``(left, right, offset)`` tuples
    :param rng: A numpy random number generator, e.g. made by ``numpy.random.default_rng()``
    :return: The breaks in ``u`` and in ``v`` (each the position after the break), or None
        if no break is allowed
    :rtype: tuple(int, int)
    """
    num_breaks = np.array([right - left - 1 for left, right, _ in allowed], dtype=float)
    if num_breaks.sum() == 0:
        return None
    left, right, offset = allowed[rng.choice(len(allowed), p=num_breaks / num_breaks.sum())]
    u_break = left + 1 + int(rng.integers(right - left - 1))
    return u_break, u_break + offset


def sample_crossover(
    tables, u, v, rng, *, u_length, v_length, min_chain_length, max_gap, u_excluded=(), v_excluded=(), max_tries=100
):
    """
    Choose a crossover between a genome ``u`` and a genome ``v`` (on chromosome 0) by
    proposing breaks of ``u`` uniformly, and accepting the first that is allowed, checking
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
      so a simulator should choose which genome is ``u`` at random.

    Two things differ from :func:`allowed_crossovers`. Blocks that overlap in ``v`` (e.g.
    near copy-number variants) end the walk rather than being trimmed. And where a region of
    ``u`` has several copies in ``v``, the homology used is that of the copy found from the
    guess, which need not be one that :func:`allowed_crossovers` would allow: it finds
    homology in mode ``"first_mrca"``, so if the region's allelic copy in ``v`` meets ``u``
    at a recent ancestor, an older (paralogous) copy isn't homologous to it, but the guess
    can still lead to that copy. This needs the guess to fall in a long enough older copy,
    and didn't happen in simulations with many duplications (see :ref:`sec_design_finding_homology`).

    Each proposal costs about the depth of the graph, whatever the genomes' lengths, but
    after ``max_tries`` breaks are rejected (e.g. if most of ``u`` is excluded), a crossover
    is chosen from all the allowed ones (with :func:`allowed_crossovers` and
    :func:`random_crossover`), which finds all the homology between the genomes, so one is
    found if any is allowed.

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
    :param int max_tries: How many breaks to propose before choosing from all the allowed
        crossovers (default 100)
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
            v_break = _allowed_break(
                tables, u, v, u_break, u_length, v_length, min_chain_length, max_gap, u_excluded, v_excluded, lineages
            )
            if v_break is not None:
                return u_break, v_break
    allowed = allowed_crossovers(
        tables, u, v, min_chain_length=min_chain_length, max_gap=max_gap, u_excluded=u_excluded, v_excluded=v_excluded
    )
    return random_crossover(allowed, rng)


def _block_at(tables, u, v, x, guess, v_length, lineages):
    """
    The block of homology containing position ``x`` of ``u``, searched for from ``guess``
    (kept within ``v``), or None
    """
    return tables.find_homology_block(u, v, x, guess=min(max(guess, 0), v_length - 1), cache=lineages)


def _allowed_break(
    tables, u, v, u_break, u_length, v_length, min_chain_length, max_gap, u_excluded, v_excluded, lineages
):
    """
    If a crossover is allowed at ``u_break`` (between positions ``u_break - 1`` and
    ``u_break`` of ``u``), by the rules of :func:`sample_crossover`, the break in ``v``,
    otherwise None
    """
    if intervals.contains(u_excluded, u_break - 1) or intervals.contains(u_excluded, u_break):
        return None
    block = _block_at(tables, u, v, u_break, u_break * v_length // u_length, v_length, lineages)
    if block is None or block.is_reversed:
        return None
    if block.u.left == u_break:
        # The break is at the start of the block: allowed if the previous block continues
        # with the same map (e.g. through a different ancestor)
        before = _block_at(tables, u, v, u_break - 1, block.map.position(u_break) - 1, v_length, lineages)
        if before is None or before.map != block.map:
            return None
    v_break = block.map.position(u_break)
    if not 0 < v_break < v_length:
        return None
    if intervals.contains(v_excluded, v_break - 1) or intervals.contains(v_excluded, v_break):
        return None
    if _chain_length(tables, u, v, block, u_length, v_length, min_chain_length, max_gap, lineages) < min_chain_length:
        return None
    return v_break


def _chain_length(tables, u, v, block, u_length, v_length, enough, max_gap, lineages):
    """
    The number of positions of ``u`` spanned by the longest chain of colinear blocks
    through ``block`` (which isn't reversed), stopping once it is at least ``enough``. A
    chain through ``block`` is a chain to its left joined to one to its right, so each
    side is searched for the furthest it reaches, separately
    """
    right = _reach(tables, u, v, block, 1, block.u.left + enough, u_length, v_length, max_gap, lineages)
    left = _reach(tables, u, v, block, -1, right - enough, u_length, v_length, max_gap, lineages)
    return right - left


def _reach(tables, u, v, block, direction, target, u_length, v_length, max_gap, lineages):
    """
    The furthest position of ``u`` reached by a chain of colinear blocks from ``block``,
    to the right (``direction`` 1, the end of its last block) or to the left (-1, the
    start of its last block), stopping once it reaches ``target``. A depth-first search:
    the first block that can follow another may lead nowhere when a different one leads
    further, so each is tried in turn, but each block is followed at most once, as how far
    it reaches doesn't depend on how it was reached
    """

    def end(b):
        return b.u.right if direction == 1 else b.u.left

    def further(x, y):
        return x > y if direction == 1 else x < y

    best = end(block)
    seen = {_key(block)}
    stack = [_next_blocks(tables, u, v, block, direction, u_length, v_length, max_gap, lineages)]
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
        stack.append(_next_blocks(tables, u, v, following, direction, u_length, v_length, max_gap, lineages))
    return best


def _key(block):
    return block.u.left, block.u.right, block.v.left, block.v.right


def _next_blocks(tables, u, v, block, direction, u_length, v_length, max_gap, lineages):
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
    # The far end of the gap, within u
    far = min(max_gap, u_length - 1 - block.u.right if direction == 1 else block.u.left - 1)
    if far < 0:
        return
    following = _block_across(tables, u, v, block, direction, far, v_length, lineages)
    if following is not None and _is_next(block, following, direction, max_gap):
        yield following
    gap = 0
    while gap <= far:
        following = _block_across(tables, u, v, block, direction, gap, v_length, lineages)
        if following is None:
            gap += 1
            continue
        if _is_next(block, following, direction, max_gap):
            yield following
        # Move past it (it contains the position stabbed, so this moves on)
        gap = following.u.right - block.u.right if direction == 1 else block.u.left - following.u.left


def _block_across(tables, u, v, block, direction, gap, v_length, lineages):
    """
    The block containing the position ``gap`` positions beyond the end of ``block`` in
    ``u`` (in ``direction``), searched for from the same offset into ``v``, or None
    """
    if direction == 1:
        return _block_at(tables, u, v, block.u.right + gap, block.v.right + gap, v_length, lineages)
    return _block_at(tables, u, v, block.u.left - 1 - gap, block.v.left - 1 - gap, v_length, lineages)


def _is_next(block, following, direction, max_gap):
    """
    Whether ``following`` can come next after ``block`` in a chain, in ``direction``
    """
    if direction == 1:
        u_gap, v_gap = following.u.left - block.u.right, following.v.left - block.v.right
    else:
        u_gap, v_gap = block.u.left - following.u.right, block.v.left - following.v.right
    return not following.is_reversed and 0 <= u_gap <= max_gap and 0 <= v_gap <= max_gap
