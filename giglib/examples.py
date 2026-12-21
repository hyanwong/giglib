"""
Small example GIGs, each with a documented source, for the docs, for tutorials, and for trying
out methods (see :ref:`sec_examples_gigs`). They are built with the core of giglib only. Where an
example records features (e.g. genes), it does so as anchored features (in the metadata of
nodes at time +inf, see :ref:`sec_tools_annotations`), so that
:func:`giglib.tools.annotations.descent` finds every copy of each in every genome.

Import it explicitly: ``import giglib.examples``.
"""

import numpy as np

from .constants import Const
from .tables import Tables

# The units of the ancestral amylase haplotype (H1a), in order along it: (name, length). The
# lengths are approximate, read off Figs. 2c and 3 of Bolognini et al. (2024)
_AMYLASE_UNITS = (
    ("left flank", 100_000),
    ("AMY2B unit", 25_000),
    ("link", 2_000),
    ("spacer", 20_000),
    ("AMY2A unit", 12_000),
    ("AMY1 unit", 30_000),
    ("right flank", 100_000),
)
# The genes, as (name, unit, left, right), within their units
_AMYLASE_GENES = (
    ("AMY2B", "AMY2B unit", 3_000, 13_000),
    ("AMY2A", "AMY2A unit", 1_000, 11_000),
    ("AMY1", "AMY1 unit", 10_000, 20_000),
)


def _same(n):
    """All ``n`` blocks of a parent, in order"""
    return [(i, False) for i in range(n)]


def _duplicate(n, i, j):
    """A tandem duplication of blocks ``i`` to ``j`` of a parent with ``n`` blocks"""
    return _same(j) + [(k, False) for k in range(i, j)] + [(k, False) for k in range(j, n)]


def _delete(n, i, j):
    """A deletion of blocks ``i`` to ``j`` of a parent with ``n`` blocks"""
    return [(k, False) for k in range(n) if not i <= k < j]


def _invert(n, i, j):
    """An inversion of blocks ``i`` to ``j`` of a parent with ``n`` blocks"""
    return _same(i) + [(k, True) for k in reversed(range(i, j))] + [(k, False) for k in range(j, n)]


class _Builder:
    """
    Builds a GIG in which each genome is a list of blocks, each a part of one unit of an
    ancestral genome, and each child is made of blocks of its parent
    """

    def __init__(self, units, time_units):
        self.tables = Tables(time_units=time_units)
        self.starts = {}  # the start of each unit in the ancestral genome
        start = 0
        for name, length in units:
            self.starts[name] = start
            start += length
        self.blocks = {}  # for each node: its blocks, as (left, right, reversed) of the ancestor

    def ancestor(self, metadata):
        """The ancestral genome, at time +inf"""
        node = self.tables.nodes.add_row(time=np.inf, metadata=metadata)
        self.blocks[node] = [(start, start + length, False) for start, length in self._unit_spans()]
        return node

    def _unit_spans(self):
        ends = sorted(self.starts.values())
        lengths = [b - a for a, b in zip(ends, ends[1:])]
        return list(zip(ends, [*lengths, self._length - ends[-1]]))

    def child(self, parent, time, blocks, *, metadata=None, sample=False):
        """
        A child of ``parent`` at ``time``, made of ``blocks`` of the parent: each ``(i,
        reversed)``, or ``(i, reversed, (a, b))`` for positions ``a`` to ``b`` of block ``i``
        only (counted from the block's left end, in the parent)
        """
        flags = Const.NODE_IS_SAMPLE if sample else 0
        node = self.tables.nodes.add_row(time=time, flags=flags, metadata=metadata)
        parent_blocks = self.blocks[parent]
        parent_starts = np.cumsum([0] + [right - left for left, right, _ in parent_blocks])
        child_left = 0
        own = []
        for block in blocks:
            i, is_reversed = block[0], block[1]
            left, right, parent_reversed = parent_blocks[i]
            a, b = block[2] if len(block) > 2 else (0, right - left)
            # The part of the ancestral unit, which runs backwards along a reversed block
            part = (right - b, right - a) if parent_reversed else (left + a, left + b)
            own.append((*part, parent_reversed != is_reversed))
            parent_left, parent_right = parent_starts[i] + a, parent_starts[i] + b
            if is_reversed:
                parent_left, parent_right = parent_right, parent_left
            self.tables.iedges.add_row(
                node,
                parent,
                child_left=child_left,
                child_right=child_left + b - a,
                parent_left=int(parent_left),
                parent_right=int(parent_right),
            )
            child_left += b - a
        self.blocks[node] = own
        return node

    @property
    def _length(self):
        return sum(length for _, length in _AMYLASE_UNITS)


def amylase():
    """
    The human amylase locus: a simplified version of the structural haplotypes of
    Bolognini et al. (2024, *Nature* 634: 617-625, https://doi.org/10.1038/s41586-024-07911-1),
    with a history that follows their Fig. 3. Discussed in :issue:`133`.

    The ancestral haplotype, H1\\ :sup:`a` (as in other great apes, Neanderthals and
    Denisovans), has one copy each of the genes AMY2B, AMY2A and AMY1, in units of segmental
    duplications between two unique flanks. The derived structures repeat these units, in
    either orientation, and some copies of AMY2A are partial (the pseudogene AMY2Ap). The
    structures are named ``HxAyBz`` for x copies of AMY1, y of AMY2A and z of AMY2B (with
    ``Ay`` and ``Bz`` left out when 1).

    The GIG has an *ancestral genome* at time +inf, whose metadata records its units under
    ``"amylase_units"`` and its genes under ``"genes"`` (each a dict with ``"left"``,
    ``"right"`` and ``"name"``), and ancestral and sample genomes whose metadata gives their
    ``"structure"`` (and some a ``"note"``). Times are in thousands of years before present
    (``time_units`` ``"kyr BP"``):

    - the ancestor of humans and Neanderthals (650 kyr BP, the split time used in the
      paper), with H1\\ :sup:`a`, and a Neanderthal sample (50 kyr BP);
    - the common ancestor of all modern haplotypes, with H3\\ :sup:`r` (279 kyr BP, as in
      the paper), made from H1\\ :sup:`a` in one step here, as the paper doesn't resolve
      how;
    - three modern lineages from it, a simplified version of the genealogy of the flank in
      the paper's Fig. 3c, on which structures arise, some more than once. (The paper finds
      extensive recurrence across the haplotypes it assembled; this example shows it by giving
      H5 two origins, and doesn't reproduce the paper's full history.) H5 arises twice, by a
      tandem duplication of the segment with the inverted AMY1 unit, the inverted AMY2Ap and
      the forward AMY1 unit after it, which adds two copies of AMY1 and one of AMY2Ap: once on
      the lineage on which the same segment is duplicated again to give H7 and then H9, and
      once beside H4A2 (Fig. 3e). H2A0 arises beside an H3\\ :sup:`r` genome (Fig. 3f),
      H1\\ :sup:`a` arises again by deletion, and H4A2B2, H2A2B2 and H3A3B3 arise in turn on
      a lineage of their own (Fig. 3g);
    - a sample at time 0 for each modern structure, and one for H3\\ :sup:`r` (the
      structure of the reference genome GRCh38). These are 10 of the paper's 11 consensus
      structures (H3A2 is left out), and one arrangement of each: the paper finds several
      for some of them. Each matches an arrangement in the paper's Fig. 2c, in the order and
      orientation of its gene copies.

    The lengths of the units, and the times not given by the paper, are approximate or
    chosen for illustration; the events follow the paper's Figs. 3e to 3g where it shows them,
    and are otherwise a plausible reconstruction.

    :return: The GIG
    :rtype: giglib.Graph
    """
    build = _Builder(_AMYLASE_UNITS, time_units="kyr BP")
    starts = build.starts
    units = [
        {"left": start, "right": start + length, "name": name}
        for (name, length), start in zip(_AMYLASE_UNITS, (starts[name] for name, _ in _AMYLASE_UNITS))
    ]
    genes = [
        {"left": starts[unit] + left, "right": starts[unit] + right, "name": name}
        for name, unit, left, right in _AMYLASE_GENES
    ]
    ancestral = build.ancestor({"structure": "H1a", "amylase_units": units, "genes": genes})
    # Blocks of the ancestral H1a: 0 left flank, 1 AMY2B unit, 2 link, 3 spacer, 4 AMY2A unit,
    # 5 AMY1 unit, 6 right flank
    archaic = build.child(ancestral, 650, _same(7), metadata={"structure": "H1a"})
    build.child(archaic, 50, _same(7), metadata={"structure": "H1a", "note": "Neanderthal"}, sample=True)
    # H3r: after the AMY1 unit, a link, the start of a spacer, an inverted AMY1 unit, an
    # inverted partial AMY2A unit (AMY2Ap), and another AMY1 unit. Its blocks: 0 left flank,
    # 1 AMY2B, 2 link, 3 spacer, 4 AMY2A, 5 AMY1, 6 link, 7 part of a spacer, 8 AMY1
    # (inverted), 9 AMY2Ap (inverted), 10 AMY1, 11 right flank
    h3r_blocks = [
        *_same(6),
        (2, False),
        (3, False, (0, 3_000)),
        (5, True),
        (4, True, (6_000, 12_000)),
        (5, False),
        (6, False),
    ]
    h3r = build.child(archaic, 279, h3r_blocks, metadata={"structure": "H3r", "note": "common ancestor"})

    def sample(node, structure):
        build.child(node, 0, _same(len(build.blocks[node])), metadata={"structure": structure}, sample=True)

    def lineage(node, time):
        """A lineage from node, with its structure unchanged"""
        structure = build.tables.nodes[node].metadata["structure"]
        return build.child(node, time, _same(len(build.blocks[node])), metadata={"structure": structure})

    # The genealogy is a simplified version of the tree of the flank in the paper's Fig. 3c
    # (not the tree of Fig. 2c, which joins similar structures). H5, H7 and H9 each arise by
    # duplicating the segment of blocks 6 to 10 of H3r (a link, part of a spacer, AMY1
    # inverted, AMY2Ap inverted, AMY1), or its last copy.
    # Lineage a: H5 (its first origin), then H7 and H9; and H2A0 beside an H3r genome (Fig. 3f)
    a = lineage(h3r, 200)
    h5 = build.child(a, 100, _duplicate(12, 6, 11), metadata={"structure": "H5"})
    sample(h5, "H5")
    h7 = build.child(h5, 40, _duplicate(17, 11, 16), metadata={"structure": "H7"})
    sample(h7, "H7")
    h9 = build.child(h7, 15, _duplicate(22, 16, 21), metadata={"structure": "H9"})
    sample(h9, "H9")
    beside_h2a0 = lineage(a, 60)
    sample(beside_h2a0, "H3r")
    h2a0 = build.child(beside_h2a0, 25, _delete(12, 2, 6), metadata={"structure": "H2A0"})
    sample(h2a0, "H2A0")
    # Lineage b: H5 again (its second origin), H1a again (by deletion), and H4A2 (Fig. 3e)
    b = lineage(h3r, 150)
    h5_again = build.child(b, 30, _duplicate(12, 6, 11), metadata={"structure": "H5", "note": "second origin"})
    sample(h5_again, "H5")
    h1a = build.child(b, 60, _delete(12, 6, 11), metadata={"structure": "H1a", "note": "by deletion"})
    sample(h1a, "H1a")
    h4a2 = build.child(b, 5, _duplicate(12, 2, 6), metadata={"structure": "H4A2"})
    sample(h4a2, "H4A2")
    # Lineage c, the duplications of AMY2B (Fig. 3g): a duplication from the AMY2B unit to
    # the part of a spacer (blocks 1 to 8), then an inversion of the AMY2Ap, giving H4A2B2; a
    # deletion of the inverted unit, giving H2A2B2; and a duplication from the AMY2B unit
    # again, giving H3A3B3
    duplicated = build.child(lineage(h3r, 120), 90, _duplicate(12, 1, 8), metadata={"structure": "H4A2B2"})
    h4a2b2 = build.child(duplicated, 70, _invert(19, 16, 17), metadata={"structure": "H4A2B2"})
    sample(h4a2b2, "H4A2B2")
    h2a2b2 = build.child(h4a2b2, 35, _delete(19, 13, 18), metadata={"structure": "H2A2B2"})
    sample(h2a2b2, "H2A2B2")
    h3a3b3 = build.child(h2a2b2, 10, _duplicate(14, 1, 8), metadata={"structure": "H3A3B3"})
    sample(h3a3b3, "H3A3B3")
    build.tables.sort()
    return build.tables.graph()
