"""
Define a generalised (genetic) inheritance graph object, which is
a validated set of GIG tables with some extra indexes etc for
efficient access.
"""

import heapq
import warnings
from collections import namedtuple

import numpy as np
import tskit

from . import provenance
from .constants import Const
from .tables import (
    IEdgeTableRow,
    IndividualTableRow,
    Locus,
    MutationTableRow,
    NodePosition,
    NodeTableRow,
    PositionMap,
    ProvenanceTableRow,
    Segment,
    Tables,
    _IEdgeMethods,
    _MutationMethods,
    _NodeMethods,
    _RowRanges,
)
from .util import as_id, complement_allele, encode_tskit_metadata, is_unknown_time, warn_tskit_name


def _read_only(arr):
    """
    Return a read-only view of a numpy array (sharing the same memory)
    """
    if arr.flags.writeable:
        arr = arr.view()
        arr.flags.writeable = False
    return arr


class Graph:
    """
    This is similar to a _tskit_ :class:`~tskit:tskit.TreeSequence`.
    An instance can be created from a :class:`Tables` object by calling
    :meth:`Tables.graph`, which freezes the tables into a GIG.
    """

    def __init__(self, tables):
        """
        Create a :class:`Graph` from a set of Tables. This is for internal use only:
        the canonical way to do this is to use  {meth}`Tables.graph`
        """
        if not isinstance(tables, Tables):
            raise ValueError("tables must be a giglib.Tables object")
        self.tables = tables
        self._rebuild_mutation_index()  # (first, as the order of the mutations is found from it)
        # Check (and record) any GIG requirements not already guaranteed by the tables
        self.tables.validate()
        self._build_parent_index()
        self._check_allele_complements()
        self.tables.freeze()
        # Cached arrays: read-only, so they can safely be shared between views
        self._iedge_map_sorted_by_parent = _read_only(self._iedge_map_sorted_by_parent)
        self._sample_ids = _read_only(self.tables.sample_nodes())

    @classmethod
    def from_tree_sequence(cls, ts):
        """
        Construct a GIG from a tree sequence.

        :param tskit.TreeSequence ts: A tree sequence object
        :return: A new GIG object
        :rtype: Graph
        """
        return cls(Tables.from_tree_sequence(ts))

    def _build_parent_index(self):
        """
        Build an index of the iedges for each parent, which (unlike the index of the
        iedges for each child) is not maintained by the tables. The tables must already
        have been validated as a GIG.
        """
        iedge_table = self.tables.iedges
        parent = iedge_table.parent
        parent_left = iedge_table.parent_left
        parent_right = iedge_table.parent_right
        node_times = self.tables.nodes.time
        # A permutation of the iedges, sorted as in tskit: first by parent time, then
        # grouped by parent ID, and within each parent by parent chromosome, then position
        self._iedge_map_sorted_by_parent = np.lexsort(
            (
                # NB: this is not totally symmetrical with the edge map sorted by child,
                # because a parent node can have multiple children at the same position
                iedge_table.child,
                # sort by max(parent_left, parent_right). This mirrors
                # the iedge row sort by max(child_left, child_right) == child_left
                np.where(parent_right > parent_left, parent_right, parent_left),
                iedge_table.parent_chromosome,
                parent,
                node_times[parent],  # Primary key
            )
        ).astype(np.int64)
        # The range of the permutation for each parent, as for the index of iedges by
        # child (each parent's iedges are adjacent in it, and ordered by chromosome)
        self._parent_rows = _RowRanges()
        order = self._iedge_map_sorted_by_parent
        self._parent_rows.add_block(parent[order], 0, iedge_table.parent_chromosome[order])

    def _range_for_parent(self, u, chromosome=None):
        """
        The range of :attr:`_iedge_map_sorted_by_parent` of the iedges with parent ``u``
        (on ``chromosome``, if given), as a (start, end) tuple ((0, 0) if none)
        """
        if chromosome is None:
            return self._parent_rows.span(u)
        return self._parent_rows.range(u, chromosome)

    def _rebuild_mutation_index(self):
        """
        Rebuild the mutations' node index before the tables are frozen, so that a Graph can
        never use a stale index. Public column accessors are read-only (see
        BaseTable._column), so columns should only change through methods that keep the
        index up to date, but it would still go stale if the underlying ``_data`` array were
        edited directly (as some library code does), so this is kept as a cheap safeguard.
        (The mutations themselves are checked by ``tables.validate()``.)
        """
        self.tables.mutations._rebuild_index()

    def _check_allele_complements(self):
        """
        Warn if there are inversions and multi-character alleles that cannot be
        complemented using the allele complements map
        """
        iedges = self.tables.iedges
        if len(self.tables.mutations) == 0 or not np.any(iedges.parent_right < iedges.parent_left):
            return
        complements = self.tables.allele_complements
        # Rule 3 of the complement rules: multi-character, not in the map, and with
        # some characters that are not in the map
        uncomplementable = sorted(
            {
                a
                for a in self.tables.mutations.derived_state
                if len(a) > 1 and a not in complements and not all(c in complements for c in a)
            }
        )
        if len(uncomplementable) > 0:
            warnings.warn(
                f"This GIG contains inversions, but the alleles {uncomplementable} cannot be "
                "complemented using tables.allele_complements, so will be treated as "
                "strand-symmetric. To silence this warning, add them to the map (mapping an "
                "allele to itself if it really is symmetric).",
                UserWarning,
                stacklevel=4,  # point to the caller of Tables.graph()
            )

    def _alleles(self, u, chromosome, left, right):
        """
        Return a list of the alleles at positions ``left`` to ``right - 1`` of node
        ``u``'s genome, with ``None`` for unknown (missing) alleles.
        See :meth:`_known_alleles`.
        """
        result = [None] * (right - left)
        for x, allele in self._known_alleles(u, chromosome, left, right).items():
            result[x - left] = allele
        return result

    def _known_alleles(self, u, chromosome, left, right):
        """
        Return a dict mapping positions (between ``left`` and ``right - 1``) of node
        ``u``'s genome to their alleles, omitting positions whose allele is unknown
        (missing). The time taken depends on the number of mutations and iedges
        traversed, not on the length of the interval.

        Each position is traced rootwards until it reaches a mutation (the most recent
        one at that node and position), or a node with no parent at that position.
        Marks change no base, so are passed over.
        Each position has at most one parent, so tracing never branches. We track
        intervals in the coordinates of the current node, with a
        :class:`~giglib.PositionMap` back to the coordinates of ``u``, which reverses
        positions if the interval has passed through an odd number of inversions.
        """
        result = {}
        complements = self.tables.allele_complements
        iedges = self.tables.iedges
        mutations = self.tables.mutations
        mut_position = mutations.position
        mut_flags = mutations.flags
        mark = int(Const.MUTATION_IS_MARK)
        state_col = mutations._extra_data_cols["derived_state"]
        stack = [(u, chromosome, left, right, PositionMap(1, 0))]
        while stack:
            v, c, a, b, to_u = stack.pop()
            # Resolve positions with mutations above v. The last mutation at a position
            # (other than a mark) is the most recent, so determines the allele inherited
            # from v.
            resolved = []
            start, end = mutations._range_for_node(v, c)
            if end > start:
                j = start + np.searchsorted(mut_position[start:end], a, side="left")
                hi = start + np.searchsorted(mut_position[start:end], b, side="left")
                while j < hi:
                    x = mut_position[j]
                    last = None
                    while j < hi and mut_position[j] == x:
                        if not mut_flags.item(j) & mark:
                            last = j
                        j += 1
                    if last is not None:
                        state = mutations._extra_data[last][state_col]
                        result[to_u.position(x)] = complement_allele(state, complements) if to_u.is_reversing else state
                        resolved.append(x)
            # Trace the unresolved intervals up through the iedges above v
            ie_ids = iedges.ids_for_child(v, chromosome=c)
            if len(ie_ids) == 0:
                continue  # no parents: unresolved positions remain missing
            ie_start, ie_end = ie_ids[0], ie_ids[-1] + 1
            child_left = iedges.child_left[ie_start:ie_end]
            child_right = iedges.child_right[ie_start:ie_end]
            for p, q in zip([a, *(x + 1 for x in resolved)], [*resolved, b]):
                if p >= q:
                    continue
                i = np.searchsorted(child_right, p, side="right")
                while i < len(child_left) and child_left[i] < q:
                    ov_a, ov_b = max(p, child_left[i]), min(q, child_right[i])
                    if ov_a < ov_b:
                        ie = iedges[ie_start + i]
                        to_parent = PositionMap.from_iedge(ie)
                        ends = to_parent.interval(ov_a, ov_b)
                        to_u_from_parent = to_parent.inverse().then(to_u)
                        stack.append((ie.parent, ie.parent_chromosome, min(ends), max(ends), to_u_from_parent))
                    i += 1
        return result

    def haplotype(self, u, *, chromosome=0, left=0, right=None, missing_data_character="N"):
        """
        Return the sequence of alleles in node ``u``'s genome, as a string. Each
        position takes the allele of the most recent mutation above it (traced up
        through the iedges, and complemented across inversions using
        ``tables.allele_complements``: alleles that cannot be complemented using the
        map, such as ``"0"`` or ``"1"``, are left unchanged). Positions with no mutation
        above them are missing data. See :ref:`sec_design_mutations`.

        For a GIG converted from a tree sequence ``ts`` without a reference sequence,
        ``haplotype(u, right=int(ts.sequence_length))`` for a sample ``u`` matches the
        corresponding sequence from :meth:`tskit:tskit.TreeSequence.alignments`. Note
        that ``right`` should be given explicitly, as the default is the length of
        ``u``'s genome implied by its iedges and mutations (see :meth:`sequence_length`),
        which may be shorter.

        If any alleles have more or less than one character (e.g. representing small
        indels), the length of the returned string will differ from ``right - left``.

        :param int u: The node (or a :class:`~giglib.graph.Node` object)
        :param int chromosome: The chromosome in ``u``'s genome (default: 0)
        :param int left: The first position to return (default: 0)
        :param int right: The position after the last one to return. If ``None``
            (default), use the sequence length of ``u`` for this chromosome.
        :param str missing_data_character: The string to use for positions with
            unknown alleles (default: ``"N"``, as for :meth:`tskit:tskit.TreeSequence.alignments`)
        :return: The haplotype
        :rtype: str
        """
        u = as_id(u)
        if right is None:
            right = self.sequence_length(u, chromosome=chromosome)
        if left < 0 or right < left:
            raise ValueError(f"Invalid interval [{left}, {right})")
        alleles = self._alleles(u, chromosome, left, right)
        return "".join(missing_data_character if a is None else a for a in alleles)

    def allele_at(self, u, position, *, chromosome=0):
        """
        Return the allele at a position in node ``u``'s genome, given by the most recent
        mutation above that position (complemented across inversions using
        ``tables.allele_complements``, with alleles that cannot be complemented using
        the map left unchanged). See :ref:`sec_design_mutations`.

        :param int u: The node (or a :class:`~giglib.graph.Node` object)
        :param int position: The position, in ``u``'s coordinates
        :param int chromosome: The chromosome in ``u``'s genome (default: 0)
        :return: The allele, or ``None`` if it is unknown (missing data)
        :rtype: str
        """
        u = as_id(u)
        if position < 0:
            raise ValueError("position must be non-negative")
        return self._alleles(u, chromosome, position, position + 1)[0]

    def ancestral_allele_at(self, u, position, *, chromosome=0):
        """
        Return the ancestral allele at a position in node ``u``'s genome. This is found
        by tracing the position up through the iedges to a node with no parent at that
        position (the "root" of that position, which may be ``u`` itself), and taking
        the *first* mutation above the root at the traced position (other than a mark),
        which by convention gives its ancestral state (see :ref:`sec_design_mutations`). As in
        :meth:`allele_at`, the allele is complemented if the path includes an odd
        number of inversions. Unlike :meth:`allele_at`, mutations below the root are
        ignored.

        :param int u: The node (or a :class:`~giglib.graph.Node` object)
        :param int position: The position, in ``u``'s coordinates
        :param int chromosome: The chromosome in ``u``'s genome (default: 0)
        :return: The ancestral allele, or ``None`` if there is no mutation above the
            root at that position (i.e. the ancestral state is unknown)
        :rtype: str
        """
        # This traces through every intermediate node, so takes time proportional to the
        # depth of the graph. A "homology index" (see the simplification design note),
        # which skips unary and coalescent nodes, could make this much faster.
        root = self.tables.lineage(as_id(u), position, chromosome=chromosome)[-1]
        u, position, chromosome = root.node, root.position, root.chromosome
        inverted = root.to_node.is_reversing  # through an odd number of inversions
        mutations = self.tables.mutations
        start, end = mutations._range_for_node(u, chromosome)
        j = start + np.searchsorted(mutations.position[start:end], position, side="left")
        while j < end and mutations.position[j] == position and mutations[j].is_mark():
            j += 1
        if j == end or mutations.position[j] != position:
            return None
        allele = mutations[j].derived_state  # the first at this position, in table order
        return complement_allele(allele, self.tables.allele_complements) if inverted else allele

    @property
    def time_units(self):
        return self.tables.time_units

    @property
    def metadata(self):
        """
        The metadata for the GIG as a whole (see :attr:`Tables.metadata`)
        """
        return self.tables.metadata

    @property
    def max_time(self):
        # Should also incorporate mutation times here
        return self.tables.nodes.time.max()

    @property
    def nodes(self):
        """
        A sequence-like view of all the :class:`~giglib.graph.Node` objects in this
        GIG, supporting ``len()``, indexing, and iteration. The node IDs are
        available as ``gig.nodes.ids``.
        """

        return GIGItemIterator(self.tables.nodes, Node)

    def filter_nodes(self, flags=None, time=None):
        """
        Return a sequence-like view of the :class:`~giglib.graph.Node` objects
        matching all the given criteria, supporting ``len()``, indexing, and
        iteration. The matching node IDs are available (as a read-only numpy array)
        via the ``.ids`` attribute of the returned view, e.g.
        ``gig.filter_nodes(time=0).ids``.

        :param int flags: If not ``None``, only return nodes for which *all* the
            bits in ``flags`` are set.
        :param time: If not ``None``, only return nodes at this time. This can be
            a single number, in which case node times must be exactly equal to this
            value, or a ``(start, end)`` pair, in which case node times must satisfy
            ``start <= time < end``.
        """
        if flags is None and time is None:
            return self.nodes
        candidates = None
        if flags is not None and (flags & Const.NODE_IS_SAMPLE):
            # Matching nodes must be a subset of the (cached) samples
            if flags == Const.NODE_IS_SAMPLE and time is None:
                return GIGItemIterator(self.tables.nodes, Node, ids=self._sample_ids)
            candidates = self._sample_ids
        ids = self.tables.nodes.filter(flags=flags, time=time, candidates=candidates)
        return GIGItemIterator(self.tables.nodes, Node, ids=ids)

    def sample_nodes(self, time=None):
        """
        Return a sequence-like view of the sample :class:`~giglib.graph.Node`
        objects. This is an alias for
        ``filter_nodes(flags=giglib.NODE_IS_SAMPLE, time=time)``. Sample node IDs
        are available via ``gig.sample_nodes().ids``: when ``time`` is ``None``
        this is a cached array, so is efficient to call repeatedly.
        """
        return self.filter_nodes(flags=Const.NODE_IS_SAMPLE, time=time)

    @property
    def individuals(self):
        """
        A sequence-like view of all the :class:`~giglib.graph.Individual` objects
        in this GIG, supporting ``len()``, indexing, and iteration.
        """
        return GIGItemIterator(self.tables.individuals, Individual)

    @property
    def iedges(self):
        """
        A sequence-like view of all the :class:`~giglib.graph.IEdge` objects
        in this GIG, supporting ``len()``, indexing, and iteration.
        """
        return GIGItemIterator(self.tables.iedges, IEdge)

    @property
    def mutations(self):
        """
        A sequence-like view of all the :class:`~giglib.graph.Mutation` objects
        in this GIG, supporting ``len()``, indexing, and iteration.
        """
        return GIGItemIterator(self.tables.mutations, Mutation)

    @property
    def provenances(self):
        """
        A sequence-like view of all the :class:`~giglib.graph.Provenance` objects
        in this GIG (its provenance records, oldest first), supporting ``len()``,
        indexing, and iteration.
        """
        return GIGItemIterator(self.tables.provenances, Provenance)

    def mutations_for_node(self, u, *, chromosome=None):
        """
        Return a sequence-like view of the :class:`~giglib.graph.Mutation` objects
        above node ``u``, ordered by chromosome, then position, then the order in
        which they occurred. If ``chromosome`` is given, only return mutations on that
        chromosome of ``u``. To get mutation IDs instead, use
        :meth:`tables.MutationTable.ids_for_node`.
        """
        u = as_id(u)
        return GIGItemIterator(
            self.tables.mutations, Mutation, ids=self.tables.mutations.ids_for_node(u, chromosome=chromosome)
        )

    # tskit names which do not exist in giglib. These exist only to guide users
    # familiar with tskit towards the giglib equivalents, and emit a TskitNameWarning

    @property
    def num_nodes(self):
        warn_tskit_name("num_nodes", "len(gig.nodes)")
        return len(self.nodes)

    @property
    def num_edges(self):
        warn_tskit_name("num_edges", "len(gig.iedges)")
        return len(self.iedges)

    @property
    def num_individuals(self):
        warn_tskit_name("num_individuals", "len(gig.individuals)")
        return len(self.individuals)

    @property
    def num_mutations(self):
        warn_tskit_name("num_mutations", "len(gig.mutations)")
        return len(self.mutations)

    @property
    def num_samples(self):
        warn_tskit_name("num_samples", "len(gig.sample_nodes())")
        return len(self._sample_ids)

    def samples(self):
        """
        Not part of the giglib API: returns sample IDs, as in tskit, but emits a
        :class:`~giglib.TskitNameWarning`. Use :meth:`sample_nodes` to get sample
        :class:`~giglib.graph.Node` objects, or ``gig.sample_nodes().ids`` to get sample IDs.
        """
        warn_tskit_name("samples()", "gig.sample_nodes() for nodes, or gig.sample_nodes().ids for IDs")
        return self._sample_ids

    def node(self, u):
        """
        Not part of the giglib API (emits a :class:`~giglib.TskitNameWarning`): use ``gig.nodes[u]``
        """
        warn_tskit_name("node(u)", "gig.nodes[u]")
        return self.nodes[u]

    def mutation(self, i):
        """
        Not part of the giglib API (emits a :class:`~giglib.TskitNameWarning`): use ``gig.mutations[i]``
        """
        warn_tskit_name("mutation(i)", "gig.mutations[i]")
        return self.mutations[i]

    def individual(self, i):
        """
        Not part of the giglib API (emits a :class:`~giglib.TskitNameWarning`): use ``gig.individuals[i]``
        """
        warn_tskit_name("individual(i)", "gig.individuals[i]")
        return self.individuals[i]

    def edges(self):
        """
        Not part of the giglib API (emits a :class:`~giglib.TskitNameWarning`): use ``gig.iedges``
        """
        warn_tskit_name("edges()", "gig.iedges")
        return self.iedges

    def iedges_for_parent(self, u, *, chromosome=None):
        """
        Return a sequence-like view of the :class:`~giglib.graph.IEdge` objects with parent ``u``,
        ordered by parent chromosome then position. If ``chromosome`` is given, only
        return iedges for that chromosome in the parent. If ``u`` is not a parent
        (or has no iedges on that chromosome), the returned view is empty.
        """
        u = as_id(u)
        start, end = self._range_for_parent(u, chromosome)
        return GIGItemIterator(self.tables.iedges, IEdge, ids=self._iedge_map_sorted_by_parent[start:end])

    def trace_down(self, u, *, chromosome=0, left=0, right=None, keep=None):
        """
        Trace the interval ``[left, right)`` of a chromosome of genome ``u`` down the graph,
        to every genome that inherits part of it. Returns a dict mapping each such node
        (``u`` included) to a list of :class:`Descent` objects: the segments of its genome
        that descend from the interval, in order along its chromosomes, each with the
        :class:`~giglib.PositionMap` from ``u``'s coordinates to the node's. A position of
        ``u`` can descend to several positions of one genome (e.g. after a duplication), but
        each position of a genome descends from at most one position of ``u``, as it has at
        most one parent.

        Nodes are visited from oldest to youngest, so each one receives the segments from
        all its parents before passing them on. If ``keep`` is given, it is called as
        ``keep(node, descents)`` at each node, with the segments that reached it, and
        returns those to record and carry on down: e.g. a simulator can stop tracing a copy
        of a feature that its rules say is no longer of interest. By default, all are kept.

        Each segment is compared with every iedge below its node on its chromosome, so the
        cost grows with the number of segments times the iedges of their nodes. See
        :ref:`sec_design_indexes` for tracing up and down.

        :param int u: The genome (node ID) to trace down from
        :param int chromosome: The chromosome of ``u`` (default 0)
        :param int left: The left end of the interval (default 0)
        :param int right: The right end of the interval (default: the length of the
            chromosome of ``u``)
        :param keep: An optional function, as described above
        :return: For each node reached, its segments that descend from the interval
        :rtype: dict(int, list(Descent))
        """
        u = as_id(u)
        if right is None:
            right = self.sequence_length(u, chromosome=chromosome)
        if not 0 <= left <= right:
            raise ValueError(f"Invalid interval [{left}, {right})")
        times = self.tables.nodes.time
        result = {}
        if left == right:
            return result
        # The segments that have reached each node not yet visited, and the nodes to visit,
        # oldest first. A node's parents are all older than it, so are visited before it
        pending = {u: [Descent(Segment(left, right, chromosome), PositionMap(1, 0))]}
        to_visit = [(-times[u], u)]
        while to_visit:
            _, node = heapq.heappop(to_visit)
            descents = _merge_descents(pending.pop(node))
            if keep is not None:
                descents = list(keep(node, descents))
            if not descents:
                continue
            result[node] = descents
            for segment, to_node in descents:
                for iedge in self.iedges_for_parent(node, chromosome=segment.chromosome):
                    lo, hi = max(segment.left, iedge.parent_min), min(segment.right, iedge.parent_max)
                    if lo >= hi:
                        continue
                    to_child = PositionMap.from_iedge(iedge).inverse()
                    ends = to_child.interval(lo, hi)
                    child = iedge.child
                    if child not in pending:
                        pending[child] = []
                        heapq.heappush(to_visit, (-times[child], child))
                    pending[child].append(
                        Descent(Segment(min(ends), max(ends), iedge.child_chromosome), to_node.then(to_child))
                    )
        return result

    def iedges_for_child(self, u, *, chromosome=None):
        """
        Return a sequence-like view of the :class:`~giglib.graph.IEdge` objects with child ``u``,
        ordered by child chromosome then left position. If ``chromosome`` is given,
        only return iedges for that chromosome in the child. To get iedge IDs instead,
        use :meth:`tables.IEdgeTable.ids_for_child`.
        """
        u = as_id(u)
        return GIGItemIterator(
            self.tables.iedges, IEdge, ids=self.tables.iedges.ids_for_child(u, chromosome=chromosome)
        )

    def chromosomes_as_child(self, u):
        """
        Return the chromosome IDs of node ``u`` that it inherits from its parents
        (i.e. those with iedges above ``u``), as a tuple in ascending order. See
        :meth:`tables.IEdgeTable.chromosomes_as_child`.
        """
        u = as_id(u)
        return self.tables.iedges.chromosomes_as_child(u)

    def chromosomes_as_parent(self, u):
        """
        Return the chromosome IDs of node ``u`` that it passes on to its children
        (i.e. those with iedges below ``u``), as a tuple in ascending order. This is
        needed e.g. for roots, which have no iedges above them.
        """
        u = as_id(u)
        return self._parent_rows.chromosomes(u)

    def chromosomes(self, u):
        """
        Return the chromosome IDs of node ``u`` that are traced by any iedge above
        or below it, or that have mutations above it, as a tuple in ascending order.
        """
        u = as_id(u)
        return tuple(
            sorted(
                set(self.chromosomes_as_child(u))
                | set(self.chromosomes_as_parent(u))
                | set(self.tables.mutations._chromosomes_for_node(u))
            )
        )

    def max_pos_as_child(self, u, *, chromosome=None):
        u = as_id(u)
        return self.tables.iedges.max_pos_as_child(u, chromosome=chromosome)

    def max_pos_as_parent(self, u, *, chromosome=None):
        u = as_id(u)
        chromosomes = self.chromosomes_as_parent(u) if chromosome is None else [chromosome]
        # On each chromosome, the last of u's iedges has the largest parent position (as
        # they are sorted by it)
        ends = [self._range_for_parent(u, c)[1] for c in chromosomes]
        positions = [self.tables.iedges[self._iedge_map_sorted_by_parent[end - 1]].parent_max for end in ends if end]
        return max(positions) if positions else None

    def max_pos(self, u, *, chromosome=None):
        """
        Return the maximum position (an exclusive bound, i.e. one more than the
        highest position) given by the iedges above or below this node, or by the
        mutations above it. This defines the known sequence length of the node u for a
        given chromosome (or the maximum position in any chromosome if not specified),
        or None if there are no such iedges or mutations.

        Mutations are included because inserted material has no parent, and its bases
        are given by mutations above the node (see :ref:`sec_design_insertions`), so an
        insertion at the end of a genome is only counted by its mutations.
        """
        u = as_id(u)
        positions = [
            self.max_pos_as_child(u, chromosome=chromosome),
            self.max_pos_as_parent(u, chromosome=chromosome),
            self.tables.mutations._max_pos_for_node(u, chromosome=chromosome),
        ]
        positions = [x for x in positions if x is not None]
        return max(positions) if positions else None

    def min_pos_as_child(self, u, *, chromosome=None):
        u = as_id(u)
        return self.tables.iedges.min_pos_as_child(u, chromosome=chromosome)

    # We don't yet define min_pos_as_parent or therefore min_pos, because
    # _iedge_map_sorted_by_parent is not sorted by lowest position, so
    # we would have to iterate through all the edges for this parent

    def sequence_length(self, u, *, chromosome=0):
        """
        Return the known sequence length of the given chromosome (default 0) of
        node u: equivalent to ``max_pos(u, chromosome=chromosome)`` (which counts the
        iedges above and below ``u``, and the mutations above it) but returns 0 rather
        than None if this is an isolated node (with no associated iedges or mutations).
        See :meth:`total_sequence_length` for the length over all chromosomes.
        """
        u = as_id(u)
        return self.max_pos(u, chromosome=chromosome) or 0

    def total_sequence_length(self, u):
        """
        Return the sum of the known sequence lengths of node ``u`` over all
        its chromosomes (0 if the node is isolated)
        """
        u = as_id(u)
        return sum(self.sequence_length(u, chromosome=c) for c in self.chromosomes(u))

    def to_tree_sequence(self, sequence_length=None, *, chromosome=0, infinite_time=None):
        """
        Convert a chromosome of this GIG to a tree sequence (a tree sequence has a single
        coordinate system: use :meth:`to_tree_sequences` for several chromosomes). This can
        only be done if each iedge on the chromosome has the same child_left as parent_left
        and the same child_right as parent_right, and none joins it to another chromosome.
        This is mainly intended for testing.

        Mutations are grouped into sites by position. Since a GIG stores ancestral
        states as mutations above roots (see :ref:`sec_design_mutations`), the first
        mutation above each root of the local tree (excluding isolated nodes) at a
        site gives that site's ancestral state. This can only be done if all the roots
        at the site have such a mutation, and they all agree. All other mutations
        become mutations in the tree sequence, and the mutations at a site must
        either all have known times, or all have unknown times. Marks are left out, as
        they change no base, and the flags of other mutations are lost, as _tskit_
        mutations have no flags (see :ref:`sec_design_mutations_marks`).

        Nodes may have infinite times in a GIG (e.g. a common ancestor of unknown age), but
        not in a tree sequence, so ``infinite_time`` is needed to convert them. Any finite
        time is arbitrary, and _tskit_'s branch-length statistics depend on it (its site
        statistics and the topology don't), so it must be chosen by the user.

        The tree sequence has all the nodes and individuals of the GIG, with the same IDs
        (nodes with no iedges on the chromosome are isolated). It also has the GIG's provenance
        records, and a record of the conversion.

        Metadata (for the GIG as a whole, and for its nodes, individuals and mutations)
        is written to the tree sequence. _tskit_ stores metadata as bytes, with one schema
        for each table, so for each table (and the top-level metadata): if every value is
        ``None`` or bytes, they are written as they are (``None`` as ``b""``), with no
        schema; otherwise, they are written as JSON (``None`` as ``null``), with
        _tskit_'s permissive JSON schema, and an error is raised if any can't be.

        :param int sequence_length: The sequence length of the resulting tree sequence
            (if ``None``, the furthest position of any iedge on the chromosome)
        :param int chromosome: The chromosome to convert (default 0)
        :param float infinite_time: The time given in the tree sequence to nodes whose time
            is infinite, which must be greater than the time of every other node and of
            every mutation with a known time (default: ``None``, raising an error if there
            are any such nodes)
        :return: A tree sequence
        :rtype: tskit.TreeSequence
        :raises ValueError: If the chromosome cannot be represented as a tree sequence

        """
        return self._chromosome_to_tree_sequence(int(chromosome), sequence_length, infinite_time)

    def to_tree_sequences(self, sequence_length=None, *, chromosomes=None, infinite_time=None):
        """
        Convert several chromosomes of this GIG to tree sequences, one for each, as for
        :meth:`to_tree_sequence`.

        :param sequence_length: The sequence length of each tree sequence: a single value
            for all of them, a list with one for each chromosome, or ``None`` (default) for
            the furthest position of any iedge on each chromosome
        :param list chromosomes: The chromosomes to convert, in order (default: all those
            with iedges, in increasing order)
        :param float infinite_time: As for :meth:`to_tree_sequence`
        :return: A list of tree sequences, one for each chromosome, in the same order
        :rtype: list
        :raises ValueError: If a chromosome cannot be represented as a tree sequence
        """
        if chromosomes is None:
            iedges = self.tables.iedges
            chromosomes = np.unique(np.concatenate((iedges.child_chromosome, iedges.parent_chromosome)))
        chromosomes = [int(c) for c in chromosomes]
        if sequence_length is None or np.isscalar(sequence_length):
            sequence_lengths = [sequence_length] * len(chromosomes)
        else:
            sequence_lengths = list(sequence_length)
            if len(sequence_lengths) != len(chromosomes):
                raise ValueError("Give one sequence length for each chromosome, or a single one for all")
        return [
            self._chromosome_to_tree_sequence(c, length, infinite_time)
            for c, length in zip(chromosomes, sequence_lengths)
        ]

    def tree_below(self, u, position, *, chromosome=0, samples=None):
        """
        The local tree below a position of genome ``u``: the genealogy of that position and of
        every copy of it in the genomes ``samples``, as a :class:`LocalTree` whose nodes are
        positions of genomes (:class:`~giglib.NodePosition` objects). Its root is the position
        of ``u``, its tips are the copies, and its other nodes are every position that the
        lineages of the copies pass through on the way up to the root. As well as copies in
        different genomes, copies in one genome can merge, where one was copied from the other
        (e.g. by a duplication, or the transposition of a transposable element), so a genome
        can have several copies in the tree, or none. See :ref:`sec_design_local_trees`.

        The position is traced down the graph (:meth:`trace_down`) to find the copies, and the
        lineage of each copy is traced back up (:meth:`Tables.lineage`) until it meets a
        position already in the tree, or ``u``. Only the descendants of the position are
        visited, never anything above ``u``, so the tracing grows with the size of the part of
        the genealogy below the position, not of the whole graph.

        ``u`` can be any node: e.g. the node of origin of a feature (see
        :func:`~giglib.tools.annotations.anchored`), to give the genealogy of every copy of
        the feature, or a recent ancestor, to give the tree below it. For the tree that
        contains a position of a sample, start from the top of its lineage, where the position
        has no parent::

            top = gig.tables.lineage(sample, x)[-1].node_position
            tree = gig.tree_below(top.node, **top.locus)

        :param int u: The genome (node ID) whose position is traced
        :param int position: The position, in ``u``'s coordinates
        :param int chromosome: The chromosome of ``u`` (default 0)
        :param list samples: The genomes whose copies to include (default: the sample nodes)
        :return: The local tree
        :rtype: LocalTree
        """
        u = as_id(u)
        wanted = set(self.sample_nodes().ids if samples is None else [as_id(v) for v in samples])
        for v in (u, *wanted):
            if not 0 <= v < len(self.nodes):
                raise ValueError(f"Node {v} is not in the node table")
        if position != int(position) or not 0 <= position < self.sequence_length(u, chromosome=chromosome):
            raise ValueError(f"Position {position} is not a position of chromosome {chromosome} of node {u}")
        root = NodePosition(u, Locus(int(position), chromosome))
        copies = []  # (NodePosition, sign)
        for v, descents in self.trace_down(
            u, chromosome=chromosome, left=root.locus.position, right=root.locus.position + 1
        ).items():
            if v in wanted:
                copies.extend(
                    (NodePosition(v, Locus(d.segment.left, d.segment.chromosome)), d.to_node.sign) for d in descents
                )
        copies.sort(key=lambda copy: _tree_order(copy[0]))
        parent = {root: None}
        sign = {root: 1}
        for copy, copy_sign in copies:
            if copy in parent:  # (the root itself, if u is a sample)
                continue
            parent[copy] = None  # (set below)
            sign[copy] = copy_sign
            # Trace up until the lineage meets a position already in the tree (at worst, the root)
            steps = self.tables.lineage(copy.node, **copy.locus, until=parent)
            child = copy
            for step in steps[1:]:
                parent[child] = step.node_position
                child = step.node_position
                # step.to_node maps the copy to this position, so gives its sign relative to the copy
                sign.setdefault(child, copy_sign * step.to_node.sign)
            assert parent[copy] is not None  # (every copy descends from the root)
        times = self.tables.nodes.time
        return LocalTree(
            root=root,
            parent=parent,
            sign=sign,
            time={p: float(times[p.node]) for p in parent},
            samples=[copy for copy, _ in copies],
            time_units=self.time_units,
        )

    def _chromosome_to_tree_sequence(self, chromosome, sequence_length, infinite_time):
        """
        Convert one chromosome of this GIG to a tree sequence (see :meth:`to_tree_sequence`)
        """
        iedges = self.tables.iedges
        on_chromosome = (iedges.child_chromosome == chromosome) | (iedges.parent_chromosome == chromosome)
        ids = np.flatnonzero(on_chromosome)
        for i in ids.tolist():
            ie = self.iedges[i]
            if ie.child_chromosome != ie.parent_chromosome:
                raise ValueError(
                    f"Cannot convert chromosome {chromosome} to a tree sequence: iedge {ie.id} joins "
                    f"chromosomes {ie.child_chromosome} and {ie.parent_chromosome}"
                )
            if ie.child_left != ie.parent_left or ie.child_right != ie.parent_right:
                raise ValueError(
                    f"Cannot convert to tree sequence: iedge {ie.id}: child "
                    f"and parent intervals are not the same in all iedges ({ie})"
                )
        if sequence_length is None:
            if len(ids) == 0:
                present = np.unique(np.concatenate((iedges.child_chromosome, iedges.parent_chromosome)))
                raise ValueError(
                    f"Chromosome {chromosome} has no iedges, so its sequence length isn't known (give "
                    f"sequence_length, or choose from the chromosomes with iedges: {present.tolist()})"
                )
            sequence_length = iedges.child_right[ids].max()
        tables = self._tskit_tables(sequence_length, infinite_time)
        for i in ids.tolist():
            ie = self.iedges[i]
            tables.edges.add_row(
                left=ie.child_left,
                right=ie.child_right,
                child=ie.child,
                parent=ie.parent,
            )
        parameters = {
            "command": "to_tree_sequence",
            "chromosome": chromosome,
            "sequence_length": sequence_length,
            "infinite_time": infinite_time,
        }
        tables.provenances.add_row(record=provenance.make_record(parameters))
        tables.sort()
        mutations = [m for m in self.mutations if m.chromosome == chromosome and not m.is_mark()]
        if len(mutations) > 0:
            self._add_tskit_mutations(tables, mutations)
        return tables.tree_sequence()

    def _tskit_tables(self, sequence_length, infinite_time=None):
        """
        Return a tskit TableCollection with the given sequence length, containing the
        nodes and individuals of this GIG (with the same IDs), its time units, and its
        provenance records (to which the caller adds a record of its conversion).

        Nodes at time +inf (e.g. a common ancestor of unknown age) are given the time
        ``infinite_time``, as _tskit_ requires finite times. Any choice is arbitrary, and
        _tskit_'s branch-length statistics depend on it (site statistics and the topology
        don't), so it must be given by the user.
        """
        time = self.tables.nodes.time
        infinite = np.isposinf(time)
        if np.any(infinite):
            # The oldest finite time of any node or mutation (mutations below an infinite
            # node must also be younger than its new time). Times may be negative.
            mutation_time = self.tables.mutations.time
            largest = max(
                time[~infinite].max(initial=-np.inf),
                mutation_time[~is_unknown_time(mutation_time)].max(initial=-np.inf),
            )
            if infinite_time is None:
                example = largest + 1 if np.isfinite(largest) else 0
                raise ValueError(
                    f"Nodes {np.flatnonzero(infinite).tolist()} have infinite times, which a tree "
                    "sequence can't have: give them a finite time with infinite_time (greater than "
                    f"every other node's and mutation's, e.g. {example}), or remove them first (e.g. "
                    "with decapitate())"
                )
            _check_infinite_time(
                infinite_time, largest, "the time of every other node and every mutation with a known time"
            )
            time = np.where(infinite, infinite_time, time)
        tables = tskit.TableCollection(sequence_length)
        tables.time_units = self.time_units
        for row in self.provenances:
            tables.provenances.add_row(record=row.record, timestamp=row.timestamp)
        # Encoded values are written with no schema, and the schema is set afterwards, as
        # tskit would otherwise encode them again
        schema, (metadata,) = encode_tskit_metadata([self.metadata], "top-level")
        tables.metadata = metadata
        tables.metadata_schema = schema
        int32_info = np.iinfo(np.int32)
        int32_min = int32_info.min
        int32_max = int32_info.max
        schema, metadata = encode_tskit_metadata([node.metadata for node in self.nodes], "node")
        for node in self.nodes:
            if node.individual < int32_min or node.individual > int32_max:
                raise ValueError(f"Cannot store individual IDs > {int32_max} in tskit")
            tables.nodes.add_row(
                time=time[node.id],
                flags=node.flags,
                individual=np.int32(node.individual),  # can safely cast
                metadata=metadata[node.id],
            )
        tables.nodes.metadata_schema = schema
        schema, metadata = encode_tskit_metadata([ind.metadata for ind in self.individuals], "individual")
        for individual in self.individuals:
            for p in individual.parents:
                if p < int32_min or p > int32_max:
                    raise ValueError(f"Cannot store individual IDs > {int32_max} in tskit")
            tables.individuals.add_row(
                parents=np.int32(individual.parents),  # can cast
                metadata=metadata[individual.id],
            )
        tables.individuals.metadata_schema = schema
        return tables

    def _add_tskit_mutations(self, tables, mutations):
        """
        Add sites and mutations to a tskit TableCollection, which already contains
        the nodes and edges of a chromosome of this GIG, given its mutations (see
        :meth:`to_tree_sequence`)
        """
        if max(m.position for m in mutations) >= tables.sequence_length:
            raise ValueError("Mutation positions must be less than the sequence length")
        by_position = {}
        for m in mutations:  # in order of occurrence, for any one node and position
            by_position.setdefault(int(m.position), []).append(m)
        ts = tables.tree_sequence()
        tree = ts.first()
        written = []  # the GIG mutations that become tskit mutations, in the order added
        for position in sorted(by_position):
            tree.seek(position)
            roots = {u for u in tree.roots if tree.num_children(u) > 0}
            ancestral_state = None
            seen_roots = set()
            other_mutations = []
            for m in by_position[position]:
                if m.node in roots and m.node not in seen_roots:
                    seen_roots.add(m.node)
                    if ancestral_state is None:
                        ancestral_state = m.derived_state
                    elif m.derived_state != ancestral_state:
                        raise ValueError(
                            f"Cannot convert to a tree sequence: the roots at position {position} "
                            "have different ancestral states"
                        )
                else:
                    other_mutations.append(m)
            if seen_roots != roots:
                raise ValueError(
                    f"Cannot convert to a tree sequence: at position {position}, not all roots "
                    "have a mutation giving an ancestral state"
                )
            known = [m.is_time_known() for m in other_mutations]
            if any(known) and not all(known):
                raise ValueError(
                    f"Cannot convert to a tree sequence: the mutations at position {position} "
                    "have a mixture of known and unknown times"
                )
            site = tables.sites.add_row(position=position, ancestral_state=ancestral_state)
            # tskit requires older mutations first at a site
            other_mutations.sort(key=lambda m: -m.time if m.is_time_known() else 0)
            for m in other_mutations:
                tables.mutations.add_row(
                    site=site,
                    node=m.node,
                    derived_state=m.derived_state,
                    time=m.time if m.is_time_known() else tskit.UNKNOWN_TIME,
                )
                written.append(m)
        # Only the mutations that are written decide how their metadata is encoded (the
        # metadata of those that become ancestral states is not kept)
        schema, metadata = encode_tskit_metadata([m.metadata for m in written], "mutation")
        tables.mutations.packset_metadata(metadata)
        tables.mutations.metadata_schema = schema
        tables.sort()
        tables.build_index()
        tables.compute_mutation_parents()

    def dump(self, file):
        """
        Save this GIG to a file, which :func:`giglib.load` loads (experimental: see
        :ref:`sec_usage_saving`). This saves its tables, as :meth:`Tables.dump`.

        :param file: The path of the file to write (a zip file, replaced if it exists, with
            the extension ``.gig`` by convention), or a ``zarr`` store (e.g. a
            ``zarr.storage.LocalStore``, for a directory)
        :raises ValueError: if any metadata can't be saved (see :ref:`sec_usage_saving`)
        """
        self.tables.dump(file)

    def dump_tables(self):
        """
        Return a copy of the tables of this GIG, which (unlike ``gig.tables``) can be
        edited, e.g. to add rows, or to run table algorithms such as
        :meth:`Tables.simplify`. Call :meth:`Tables.graph` on the edited tables to make a
        new GIG.

        :return: An editable copy of the tables
        :rtype: Tables
        """
        return self.tables.copy()

    def decapitate(self, time, *, discard_old_mutations=False):
        """
        Return a new GIG with all nodes at least as old as ``time`` removed. See
        :meth:`Tables.decapitate` for details, including how mutations are treated.

        :param float time: The cutoff time
        :param bool discard_old_mutations: If False (default), record the alleles
            produced by old mutations using new mutations, so that the haplotypes of the
            remaining nodes are unchanged. If True, simply discard old mutations. See
            :meth:`Tables.decapitate`.
        :return: A new GIG object
        :rtype: Graph
        """
        tables = self.dump_tables()
        tables.decapitate(time, discard_old_mutations=discard_old_mutations)
        return self.__class__(tables)

    def trim_to_ancestry(self, nodes=None):
        """
        Trim the iedges to the ancestry of the given nodes, changing only the iedges: this
        is identical to the :meth:`Tables.trim_to_ancestry` method (which describes what is
        kept), but returns a new GIG instead.

        :param list nodes: The node IDs (or :class:`~giglib.graph.Node` objects) whose
            ancestry is kept. If None (default), use the sample nodes.
        :return: A new GIG object
        :rtype: Graph
        """
        new_tables = self.dump_tables()
        new_tables.trim_to_ancestry(None if nodes is None else [as_id(u) for u in nodes])
        return new_tables.graph()

    def keep_intervals(self, node, intervals, *, chromosome=0, align_coordinates=False):
        """
        Return a new GIG keeping only the material that shares its ancestry with the
        given intervals of the genome of ``node``. See :meth:`Tables.keep_intervals`.

        :param int node: The node ID (or :class:`~giglib.graph.Node` object) whose
            genome the intervals are on
        :param list intervals: A list of ``(left, right)`` intervals
        :param int chromosome: The chromosome the intervals are on (default: 0)
        :param bool align_coordinates: Whether to give the kept material new coordinates,
            aligned by inheritance (default: False)
        :return: A new GIG object
        :rtype: Graph
        """
        tables = self.dump_tables()
        tables.keep_intervals(as_id(node), intervals, chromosome=chromosome, align_coordinates=align_coordinates)
        return tables.graph()

    def trim(self):
        """
        Return a new GIG with the empty space at the left of each genome removed. See
        :meth:`Tables.trim`, which describes how much each genome is shifted.

        :return: A new GIG object
        :rtype: Graph
        """
        tables = self.dump_tables()
        tables.trim()
        return tables.graph()

    def simplify(self, samples=None, *, horizon=None, keep=None, iedges_only=False, record_provenance=True):
        """
        Simplify a GIG, keeping only what is needed to describe the ancestry of the
        samples. This is identical to the :meth:`Tables.simplify` method (which describes
        what is kept, and also returns the map from old to new node IDs), but returns a
        new GIG instead.

        :param list samples: The node IDs (or :class:`~giglib.graph.Node` objects) of the
            samples to simplify with respect to. If None (default), use the current
            sample nodes.
        :param float horizon: The time back to which lineages are traced, for restricted
            simplification: nodes at least this old are kept unchanged (see
            :meth:`Tables.simplify`). If None (default), lineages are traced to the roots.
        :param str keep: Where the nodes ancestral to the samples are kept,
            ``"coalescent"`` or ``"ancestral"`` (see :meth:`Tables.simplify`). If None
            (default), ``"ancestral"`` if ``iedges_only`` is True, and ``"coalescent"``
            otherwise.
        :param bool iedges_only: If True, change only the iedges (default: False)
        :param bool record_provenance: If True (default), add a record of this operation
            to the provenance table
        :return: A new GIG object
        :rtype: Graph
        """
        new_tables = self.dump_tables()
        new_tables.simplify(
            None if samples is None else [as_id(u) for u in samples],
            horizon=horizon,
            keep=keep,
            iedges_only=iedges_only,
            record_provenance=record_provenance,
        )
        return new_tables.graph()

    def find_homology(
        self,
        u,
        v,
        *,
        mode="first_mrca",
        u_chromosome=None,
        v_chromosome=None,
        u_left=0,
        u_right=None,
        time_cutoff=None,
    ):
        """
        Find the homology between genomes ``u`` and ``v``: a wrapper around
        :meth:`Tables.find_homology`, which describes the parameters. Unlike the tables
        method, ``u`` and ``v`` can be either node IDs or :class:`~giglib.graph.Node`
        objects.

        :rtype: list(Homology)
        """
        return self.tables.find_homology(
            as_id(u),
            as_id(v),
            mode=mode,
            u_chromosome=u_chromosome,
            v_chromosome=v_chromosome,
            u_left=u_left,
            u_right=u_right,
            time_cutoff=time_cutoff,
        )

    def find_homology_block(
        self,
        u,
        v,
        position,
        *,
        guess=None,
        u_chromosome=0,
        v_chromosome=0,
        max_steps=20,
        cache=None,
        return_empty_stretch=False,
    ):
        """
        Find a block of homology between genomes ``u`` and ``v`` that contains a single
        position of ``u``: a wrapper around :meth:`Tables.find_homology_block`, which
        describes the parameters. Unlike the tables method, ``u`` and ``v`` can be either
        node IDs or :class:`~giglib.graph.Node` objects.

        :return: The block, or None if no homologue is found. With ``return_empty_stretch``,
            a tuple ``(block, stretch)``, as described in :meth:`Tables.find_homology_block`
        :rtype: Homology or tuple(Homology, Segment)
        """
        return self.tables.find_homology_block(
            as_id(u),
            as_id(v),
            position,
            guess=guess,
            u_chromosome=u_chromosome,
            v_chromosome=v_chromosome,
            max_steps=max_steps,
            cache=cache,
            return_empty_stretch=return_empty_stretch,
        )


class GIGItemIterator:
    """
    A sequence-like view of items in a GIG that are represented as table rows,
    such as nodes, iedges, and individuals, optionally restricted to a subset of
    IDs. Supports ``len()``, indexing, and iteration, returning objects (rather than
    IDs). Since it has a ``__len__`` method, it plays nicely with progressbar
    output from tqdm (e.g. ``for ie in tqdm.tqdm(gig.iedges): ...``)
    """

    def __init__(self, table, cls, ids=None):
        # If ids is None, the view covers all rows in the table
        self._ids = None if ids is None else _read_only(np.asarray(ids))
        self.table = table
        self.cls = cls

    @property
    def ids(self):
        """
        The IDs of the items in this view, as a read-only numpy array
        """
        if self._ids is None:
            self._ids = _read_only(np.arange(len(self.table), dtype=np.int64))
        return self._ids

    def __getitem__(self, index):
        if self._ids is None:
            # The index is the ID, so must be normalised and bounds-checked here:
            # otherwise numpy would wrap a too-negative index round to the end.
            n = len(self.table)
            i = index + n if index < 0 else index
            if not 0 <= i < n:
                raise IndexError(f"index {index} is out of range for {n} items")
            i = int(i)  # e.g. if a numpy integer was used as the index
            return self.cls(*self.table[i], i)
        else:
            true_id = int(self._ids[index])
            return self.cls(*self.table[true_id], true_id)

    def __len__(self):
        if self._ids is None:
            return len(self.table)
        else:
            return len(self._ids)

    def __iter__(self):
        if self._ids is None:
            for i in range(len(self.table)):
                yield self.cls(*self.table[i], i)
        else:
            for i in self._ids.tolist():  # as Python ints
                yield self.cls(*self.table[i], i)


class IEdge(_IEdgeMethods, namedtuple("IEdge", (*IEdgeTableRow._fields, "id"))):
    """
    A single interval edge in a Graph. This has the same fields and properties as an
    :class:`~giglib.tables.IEdgeTableRow`, and also has an ID. Since the iedges in a
    graph are guaranteed to be valid (e.g. the child and parent intervals have the
    same length), it also has properties and methods that rely on validity, such as
    :attr:`span` and :meth:`transform_position`, which are not available on table rows.
    """

    @property
    def span(self):
        """
        The length of the inherited interval, which is the same in the child and the
        parent (i.e. ``child_right - child_left``, or ``abs(parent_span)``)
        """
        return self.child_right - self.child_left

    def transform_position(self, x, direction):
        """
        Transform a position from child coordinates to parent coordinates
        (``direction=Const.ROOTWARDS``), or from parent to child coordinates
        (``direction=Const.LEAFWARDS``). If this is an inversion then an edge such as
        [0, 10) -> (10, 0] maps position 0 to 9, and position 9 to 0 (see
        :class:`~giglib.PositionMap`, which does the mapping).

        :raises ValueError: If the position is not in the child interval (rootwards)
            or the parent interval (leafwards)
        """
        if direction == Const.ROOTWARDS:
            if not self.child_min <= x < self.child_max:
                raise ValueError(f"Position {x} not in child interval for {self}")
            return PositionMap.from_iedge(self).position(x)
        elif direction == Const.LEAFWARDS:
            if not self.parent_min <= x < self.parent_max:
                raise ValueError(f"Position {x} not in parent interval for {self}")
            return PositionMap.from_iedge(self).inverse().position(x)
        raise ValueError(f"Direction must be Const.ROOTWARDS or Const.LEAFWARDS, not {direction}")


class Descent(namedtuple("Descent", "segment, to_node")):
    """
    A segment of a genome that descends from the genome that a downward trace started from,
    as returned by :meth:`Graph.trace_down`: ``segment`` is a :class:`~giglib.Segment` in
    the genome's own coordinates, and ``to_node`` is the :class:`~giglib.PositionMap` from
    the coordinates of the starting genome to this genome's (so ``to_node.inverse()`` gives
    which part of the starting genome the segment came from).
    """

    __slots__ = ()


def _merge_descents(descents):
    """
    The descents in order along the chromosomes, with adjacent ones merged if they have the
    same map (so continue each other in the starting genome too)
    """
    merged = []
    for descent in sorted(descents, key=lambda d: (d.segment.chromosome, d.segment.left)):
        if merged:
            last = merged[-1]
            if (
                last.segment.chromosome == descent.segment.chromosome
                and last.segment.right == descent.segment.left
                and last.to_node == descent.to_node
            ):
                merged[-1] = Descent(last.segment._replace(right=descent.segment.right), last.to_node)
                continue
        merged.append(descent)
    return merged


def _tree_order(node_position):
    """The order of the nodes of a :class:`LocalTree`: by genome, chromosome and position"""
    return (node_position.node, node_position.locus.chromosome, node_position.locus.position)


class LocalTree:
    """
    A local tree of a GIG, as returned by :meth:`Graph.tree_below`: the genealogy of one
    position (the root) and of its copies in a set of sample genomes. Each node of the tree is
    a :class:`~giglib.NodePosition`, a position of a genome, and the methods take and return
    them directly; a genome can have several positions in the tree (e.g. after a duplication).
    Every position that the lineages pass through is a node, including those with one child.
    The names follow ``tskit.Tree`` where the meaning is the same. See
    :ref:`sec_design_local_trees`.

    A ``LocalTree`` is complete when it is made, and isn't changed afterwards. It isn't made
    directly, but by :meth:`Graph.tree_below`.
    """

    def __init__(self, *, root, parent, sign, time, samples, time_units):
        self._root = root
        self._parent = parent
        self._sign = sign
        self._time = time
        self._samples = tuple(samples)
        self.time_units = time_units
        children = {p: [] for p in parent}
        for p, q in parent.items():
            if q is not None:
                children[q].append(p)
        self._children = {p: tuple(sorted(c, key=_tree_order)) for p, c in children.items()}

    @property
    def root(self):
        """The root of the tree: the position whose genealogy this is"""
        return self._root

    def __len__(self):
        """The number of nodes (positions) in the tree"""
        return len(self._parent)

    def __contains__(self, node_position):
        return node_position in self._parent

    def parent(self, node_position):
        """The parent of a node of the tree, as a :class:`~giglib.NodePosition` (``None`` at the root)"""
        return self._parent[node_position]

    def children(self, node_position):
        """The children of a node of the tree, in order of genome, chromosome and position"""
        return self._children[node_position]

    def time(self, node_position):
        """The time of a node of the tree (the time of its genome, which can be +inf)"""
        return self._time[node_position]

    def sign(self, node_position):
        """1 if the position is in the same orientation as the root, -1 if reversed"""
        return self._sign[node_position]

    def samples(self):
        """
        The copies of the root in the sample genomes, in order of genome, chromosome and
        position. A sample can also be an internal node (e.g. an ancient sample, ancestral to
        others), or the root.
        """
        return self._samples

    def nodes(self):
        """The nodes of the tree in preorder: the root first, and each node before its children"""
        order = []
        stack = [self._root]
        while stack:
            p = stack.pop()
            order.append(p)
            stack.extend(reversed(self._children[p]))
        return order

    def to_tree_sequence(self, infinite_time=None):
        """
        The tree as a _tskit_ tree sequence of length 1, with one tree, and a node for each
        position (in :meth:`nodes` order), whose metadata gives it as ``{"node": v,
        "position": x, "chromosome": c, "sign": s}``. The copies in the samples are its
        samples. All the nodes are kept, including those with one child: the tree sequence's
        ``simplify()`` keeps only the samples and the branch points (so also removes the root,
        if it has one child, unless given ``keep_input_roots=True``).

        :param float infinite_time: The time to give nodes at time +inf, which a tree sequence
            can't have: it must be finite, and greater than every other time in the tree. Only
            needed if there are such nodes (default: None)
        :rtype: tskit.TreeSequence
        """
        order = self.nodes()
        finite = [t for t in self._time.values() if np.isfinite(t)]
        if len(finite) < len(order):
            if infinite_time is None:
                raise ValueError("The tree has nodes at time +inf, so infinite_time is needed")
            _check_infinite_time(infinite_time, max(finite, default=-np.inf), "every other time in the tree")
        samples = set(self._samples)
        tables = tskit.TableCollection(sequence_length=1)
        tables.time_units = self.time_units
        tables.nodes.metadata_schema = tskit.MetadataSchema.permissive_json()
        ids = {}
        for p in order:
            v, (x, c) = p
            t = self._time[p]
            ids[p] = tables.nodes.add_row(
                time=t if np.isfinite(t) else infinite_time,
                flags=tskit.NODE_IS_SAMPLE if p in samples else 0,
                metadata={"node": int(v), "position": int(x), "chromosome": int(c), "sign": int(self._sign[p])},
            )
            if self._parent[p] is not None:
                tables.edges.add_row(0, 1, ids[self._parent[p]], ids[p])
        tables.sort()
        return tables.tree_sequence()


class Node(_NodeMethods, namedtuple("Node", (*NodeTableRow._fields, "id"))):
    """
    An object representing a single node in a :class:`Graph`. This acts like an
    :class:`~giglib.tables.NodeTableRow` but also has an ID.
    """


class Mutation(_MutationMethods, namedtuple("Mutation", (*MutationTableRow._fields, "id"))):
    """
    An object representing a single mutation in a :class:`Graph`. This acts like a
    :class:`~giglib.tables.MutationTableRow` but also has an ID.
    """


class Individual(namedtuple("Individual", (*IndividualTableRow._fields, "id"))):
    """
    An object representing a single individual in a :class:`Graph`. This acts like an
    :class:`~giglib.tables.IndividualTableRow` but also has an ID.
    """

    pass


class Provenance(namedtuple("Provenance", (*ProvenanceTableRow._fields, "id"))):
    """
    An object representing a single provenance record in a :class:`Graph`. This acts like a
    :class:`~giglib.tables.ProvenanceTableRow` but also has an ID.
    """

    pass


def _check_infinite_time(infinite_time, largest, description):
    """
    Check that ``infinite_time``, the time to give nodes at time +inf in a tree sequence, is
    finite and greater than ``largest``, the largest time it must exceed (``description``)
    """
    if not (np.isfinite(infinite_time) and infinite_time > largest):
        raise ValueError(f"infinite_time must be finite, and greater than {description} ({largest})")
