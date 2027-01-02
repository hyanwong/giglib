import bisect
import collections
import dataclasses
import heapq
import itertools
import logging
import math
import types
from copy import deepcopy

import numpy as np
import numpy.typing as npt
import sortedcontainers
import tskit

from . import fileformat, provenance
from . import intervals as interval_sets
from .constants import Const, ValidityFlags
from .util import (
    DEFAULT_ALLELE_COMPLEMENTS,
    complement_allele,
    decode_tskit_metadata,
    is_unknown_time,
    truncate_rows,
    warn_tskit_name,
)

NULL = Const.NULL  # alias for tskit.NULL
_node_table_versions = itertools.count()
# The ValidityFlags as plain ints, for speed when testing many flags (see Tables._check_iedges)
_BITS = types.SimpleNamespace(
    **{name: int(flag) for name, flag in ValidityFlags.__members__.items()}
)  # unique versions of node tables (see NodeTable._changed)
NODE_IS_SAMPLE = Const.NODE_IS_SAMPLE  # alias for tskit.NODE_IS_SAMPLE
NODE_HAS_RECOMBINATION_RATE = Const.NODE_HAS_RECOMBINATION_RATE
MUTATION_IS_MARK = Const.MUTATION_IS_MARK


class _UnpackableAsKeywords:
    """
    A mixin for named tuples, allowing them to be unpacked as keyword arguments
    using ``**``, e.g. ``gig.allele_at(u, **position)``. This works because the
    field names match the argument names used throughout the API. Otherwise, these
    behave exactly as named tuples: iterating gives the values (not the field names),
    and indexing with an integer or slice works as normal.
    """

    __slots__ = ()

    def keys(self):
        return self._fields

    def __getitem__(self, key):
        if isinstance(key, str):
            return getattr(self, key)
        return super().__getitem__(key)


class Segment(_UnpackableAsKeywords, collections.namedtuple("Segment", "left, right, chromosome")):
    """
    A segment of a chromosome, defined by its left (inclusive) and right (exclusive)
    positions and chromosome ID. This is a named tuple, which can also be unpacked as
    keyword arguments, e.g. ``gig.haplotype(u, **segment)``.
    """

    __slots__ = ()


class Locus(_UnpackableAsKeywords, collections.namedtuple("Locus", "position, chromosome")):
    """
    A single position on a chromosome, in the coordinates of a particular node (so not
    shared by all genomes, as a locus in reference coordinates would be). Like
    :class:`Segment`, the chromosome ID comes after the position. This is a named tuple,
    which can also be unpacked as keyword arguments, e.g. ``gig.allele_at(u, **locus)``.
    """

    __slots__ = ()


class NodePosition(collections.namedtuple("NodePosition", "node, locus")):
    """
    A position in the genome of a node: ``locus`` is a :class:`Locus` (a position and a
    chromosome), in the coordinates of ``node``, as the API takes them, e.g.
    ``gig.allele_at(p.node, **p.locus)``. It can be unpacked as
    ``node, (position, chromosome) = p``.
    """

    __slots__ = ()


class Homology(collections.namedtuple("Homology", "u, v, mrca, mrca_segment")):
    """
    A pair of homologous segments, as returned by :meth:`Tables.find_homology`: the
    :class:`Segment` ``u`` of one genome and the :class:`Segment` ``v`` of another trace
    back to the same segment, ``mrca_segment``, of their most recent common ancestor, the
    node ``mrca``. This is homology by descent, not sequence similarity (see
    :ref:`sec_usage_homology`).

    Positions in ``u`` increase from ``u.left`` to ``u.right``, and correspond, in order, to
    positions running from ``v.left`` towards ``v.right``, and from ``mrca_segment.left``
    towards ``mrca_segment.right``. So if ``v`` is reversed relative to ``u`` (e.g. through
    an inversion), ``v.left > v.right``, as for the parent interval of an inverted iedge
    (and likewise for ``mrca_segment``).
    """

    __slots__ = ()

    @property
    def map(self):
        """
        The :class:`PositionMap` from positions in ``u`` to the homologous positions in
        ``v``
        """
        return PositionMap.from_intervals((self.u.left, self.u.right), (self.v.left, self.v.right))

    @property
    def length(self):
        """
        The number of homologous positions
        """
        return self.u.right - self.u.left

    @property
    def is_reversed(self):
        """
        Whether ``v`` is reversed relative to ``u``
        """
        return self.v.left > self.v.right


class LineageStep(collections.namedtuple("LineageStep", "node, position, chromosome, iedge, span, to_node")):
    """
    A step of the lineage of a position, as returned by :meth:`Tables.lineage`: the
    ``position`` on ``chromosome`` of ``node`` that the traced position reaches, through
    the iedge ``iedge`` (``NULL``, i.e. -1, for the first step, at the traced genome itself).
    ``to_node`` is the :class:`PositionMap` from the traced genome to the node, and
    ``span`` is the :class:`Segment` of the traced genome, around the traced position,
    that reaches the node through the same iedges, so with the same map (its "local
    tree", up to this node). The span of the first step has no right end (``math.inf``).
    """

    __slots__ = ()

    @property
    def node_position(self):
        """
        The :class:`NodePosition` that this step reaches
        """
        return NodePosition(self.node, Locus(self.position, self.chromosome))


class PositionMap(collections.namedtuple("PositionMap", "sign, offset")):
    """
    A map from the coordinates of one genome to those of another, as made by an
    iedge: a shift, which also reverses the order of positions if ``sign`` is
    ``-1`` (an inversion). This is the one place where coordinates are mapped
    through iedges, so all the code that does so uses it.

    There are two kinds of coordinate, which map differently when the order is
    reversed:

    * The *ends of an interval* (e.g. ``child_left`` and ``child_right``) lie
      between positions. An end ``x`` maps to ``sign * x + offset``, so an
      interval ``[left, right)`` maps to the ends ``(sign * left + offset,
      sign * right + offset)``. If the order is reversed, the first end is larger
      than the second, as for the parent interval of an inverted iedge.
    * A *position* ``x`` is the base between the ends ``x`` and ``x + 1``. It maps
      to the base between the ends that they map to, so to ``x + offset``, or
      ``offset - x - 1`` if reversed.

    For example, an iedge whose child interval ``[10, 20)`` is inherited from the
    parent interval ``(30, 20]`` maps the ends 10 and 20 to 30 and 20, and the
    positions 10 and 19 to 29 and 20:

    >>> m = PositionMap.from_intervals((10, 20), (30, 20))
    >>> m
    PositionMap(sign=-1, offset=40)
    >>> m.interval(10, 20), m.position(10), m.position(19)
    ((30, 20), 29, 20)

    Maps along a chain of iedges combine into a single map with :meth:`then`, and
    :meth:`inverse` maps back the other way.
    """

    __slots__ = ()

    @classmethod
    def from_intervals(cls, interval, new_interval):
        """
        Return the map that takes the ends of ``interval`` to the corresponding ends
        of ``new_interval``. If one interval has its ends in increasing order and the
        other in decreasing order, the map reverses the order of positions.

        :param tuple(int, int) interval: The (left, right) ends of the interval
        :param tuple(int, int) new_interval: The ends that ``left`` and ``right`` map
            to, respectively
        :raises ValueError: If the intervals have different lengths
        """
        (left, right), (new_left, new_right) = interval, new_interval
        if abs(right - left) != abs(new_right - new_left):
            raise ValueError(f"Intervals {interval} and {new_interval} have different lengths")
        sign = -1 if (left < right) != (new_left < new_right) else 1
        return cls(sign, new_left - sign * left)

    @classmethod
    def from_iedge(cls, iedge):
        """
        Return the map from the child coordinates of an iedge to its parent
        coordinates. The :meth:`inverse` maps from parent to child coordinates.

        :param iedge: An :class:`~tables.IEdgeTableRow` or :class:`~graph.IEdge`
        """
        return cls.from_intervals((iedge.child_left, iedge.child_right), (iedge.parent_left, iedge.parent_right))

    @property
    def is_reversing(self):
        """
        Whether this map reverses the order of positions (e.g. through an odd
        number of inversions), in which case alleles are complemented.
        """
        return self.sign < 0

    def interval(self, left, right):
        """
        Map the ends of the interval ``[left, right)``. If the map reverses the
        order of positions, the first end returned is larger than the second.

        :return: The mapped ``(left, right)`` ends
        :rtype: tuple(int, int)
        """
        return self.sign * left + self.offset, self.sign * right + self.offset

    def position(self, x):
        """
        Map a single position (base) ``x``.

        :rtype: int
        """
        return x + self.offset if self.sign > 0 else self.offset - x - 1

    def inverse(self):
        """
        Return the map that undoes this one.

        :rtype: PositionMap
        """
        return PositionMap(self.sign, -self.sign * self.offset)

    def then(self, other):
        """
        Return the map that applies this map, followed by ``other``. For example, if
        ``a`` maps a child to its parent, and ``b`` maps the parent to the
        grandparent, ``a.then(b)`` maps the child to the grandparent.

        :rtype: PositionMap
        """
        return PositionMap(other.sign * self.sign, other.sign * self.offset + other.offset)


class _IEdgeMethods:
    """
    Properties and methods shared by iedge table rows (:class:`IEdgeTableRow`) and
    iedge objects in a graph (:class:`~giglib.graph.IEdge`). These do not assume that
    the iedge is valid (e.g. that ``child_left < child_right``, or that the child and
    parent intervals have the same length), as table rows may not have been validated.
    Those that rely on validity are only defined on :class:`~giglib.graph.IEdge`.
    """

    __slots__ = ()

    @property
    def child_span(self):
        """
        The span of the child interval, ``child_right - child_left`` (positive
        for a valid iedge)
        """
        return self.child_right - self.child_left

    @property
    def parent_span(self):
        """
        The span of the parent interval, ``parent_right - parent_left``. This is
        negative if the iedge is an inversion.
        """
        return self.parent_right - self.parent_left

    def is_inversion(self):
        """
        Is the parent interval in the opposite orientation to the child interval
        """
        return self.parent_span * self.child_span < 0

    def is_simple_inversion(self):
        """
        Is this an in-situ inversion, where the child and parent coordinates are simply swapped
        """
        return self.parent_left == self.child_right and self.parent_right == self.child_left

    @property
    def parent_max(self):
        """
        The upper (exclusive) bound of the parent interval, i.e. one more than the
        highest parent position inherited through this iedge. This is
        ``max(parent_left, parent_right)``, as for an inversion, ``parent_left >
        parent_right``. For example, an inverted iedge with ``parent_left=10`` and
        ``parent_right=0`` inherits parent positions 0 to 9, so ``parent_max`` is 10.
        """
        return max(self.parent_right, self.parent_left)

    @property
    def parent_min(self):
        """
        The lower (inclusive) bound of the parent interval, i.e. the lowest parent
        position inherited through this iedge. This is ``min(parent_left,
        parent_right)``, as for an inversion, ``parent_left > parent_right``.
        """
        return min(self.parent_right, self.parent_left)

    @property
    def child_max(self):
        """
        The upper (exclusive) bound of the child interval, i.e. one more than the
        highest child position covered by this iedge. For a valid iedge, this is
        ``child_right``.
        """
        return max(self.child_right, self.child_left)

    @property
    def child_min(self):
        """
        The lower (inclusive) bound of the child interval, i.e. the lowest child
        position covered by this iedge. For a valid iedge, this is ``child_left``.
        """
        return min(self.child_right, self.child_left)

    @property
    def child_segment(self):
        """
        The segment of the child chromosome for this edge
        """
        return Segment(self.child_left, self.child_right, self.child_chromosome)

    @property
    def parent_segment(self):
        """
        The segment of the parent chromosome for this edge
        """
        return Segment(self.parent_left, self.parent_right, self.parent_chromosome)


class IEdgeTableRow(
    _IEdgeMethods,
    collections.namedtuple(
        "IEdgeTableRow",
        ", ".join(
            [
                "child",
                "parent",
                "child_left",
                "child_right",
                "parent_left",
                "parent_right",
                "child_chromosome",
                "parent_chromosome",
                "edge",
            ]
        ),
    ),
):
    """
    A row in an IEdgeTable. This is a named tuple, so the fields can be accessed
    by name as well as by index.
    """


class _NodeMethods:
    """
    Methods shared by node table rows (:class:`NodeTableRow`) and node objects in a
    graph (:class:`~giglib.graph.Node`)
    """

    __slots__ = ()

    def is_sample(self):
        """
        Is this node flagged as a sample
        """
        return bool(self.flags & NODE_IS_SAMPLE)


class NodeTableRow(
    _NodeMethods,
    collections.namedtuple(
        "NodeTableRow",
        ", ".join(["time", "flags", "individual", "metadata"]),
    ),
):
    pass


class IndividualTableRow(collections.namedtuple("IndividualTableRow", "flags, location, parents, metadata")):
    pass


class ProvenanceTableRow(collections.namedtuple("ProvenanceTableRow", "timestamp, record")):
    pass


class _MutationMethods:
    """
    Methods shared by mutation table rows (:class:`MutationTableRow`) and mutation
    objects in a graph (:class:`~giglib.graph.Mutation`)
    """

    __slots__ = ()

    def is_time_known(self):
        """
        Return ``True`` if the time of this mutation is known
        """
        return not is_unknown_time(self.time)

    def is_mark(self):
        """
        Return ``True`` if this mutation is a *mark*, which records something about a
        point without changing the sequence (see :ref:`sec_design_mutations_marks`)
        """
        return bool(self.flags & MUTATION_IS_MARK)

    # Unknown times are NaNs, which would otherwise make identical rows compare unequal
    def _comparable(self):
        return tuple(
            "unknown" if (i == self._fields.index("time") and is_unknown_time(x)) else x for i, x in enumerate(self)
        )

    def __eq__(self, other):
        if not isinstance(other, tuple) or len(self) != len(other):
            return False
        if not hasattr(other, "_comparable"):
            return tuple.__eq__(self, other)
        return self._comparable() == other._comparable()

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash(self._comparable())


class MutationTableRow(
    _MutationMethods,
    collections.namedtuple("MutationTableRow", "node, position, chromosome, time, flags, derived_state, metadata"),
):
    """
    A row in a :class:`MutationTable`. The ``position`` is in the coordinates of
    ``node`` for the given ``chromosome``, and the ``derived_state`` replaces the
    base at that position, unless the row is a *mark* (its ``flags`` include
    :data:`~giglib.MUTATION_IS_MARK`), which changes no base. See
    :ref:`sec_design_mutations` for details.
    """


# The error for any attempt to edit the frozen tables of a Graph
FROZEN_MESSAGE = (
    "These tables belong to a Graph, so can't be changed: use Graph.dump_tables() to get tables you can edit"
)


def _padded(array, shape):
    """``array`` (1-D or 2-D) cut or extended with zeros to ``shape`` (a copy)"""
    result = np.zeros(shape, dtype=array.dtype)
    region = tuple(slice(0, min(new, old)) for new, old in zip(shape, array.shape))
    result[region] = array[region]
    return result


class _RowRanges:
    """
    An index of the rows of a table by node ID and chromosome (e.g. iedges by child and
    child chromosome, or mutations by node and chromosome): for each node, and for each
    node and chromosome, the first row and one more than the last, whether or not the
    rows are adjacent. If they are, the rows between are exactly the node's rows (on that
    chromosome), which the table's validity flags record. Arrays indexed by node ID (and
    chromosome), so that a lookup takes constant time. Each node costs 16 bytes, plus 16
    bytes for each chromosome up to the largest chromosome ID, so chromosomes should be
    numbered 0, 1, 2, ... (see :ref:`sec_design_indexes`).
    """

    def __init__(self):
        # An end of 0 means no rows (as does a node or chromosome beyond the arrays).
        # For each node, on any chromosome
        self.start = np.zeros(0, dtype=np.int64)
        self.end = np.zeros(0, dtype=np.int64)
        # For each node (row) and chromosome (column)
        self.chromosome_start = np.zeros((0, 1), dtype=np.int64)
        self.chromosome_end = np.zeros((0, 1), dtype=np.int64)

    def copy(self):
        copy = _RowRanges()
        copy.start, copy.end = self.start.copy(), self.end.copy()
        copy.chromosome_start, copy.chromosome_end = self.chromosome_start.copy(), self.chromosome_end.copy()
        return copy

    def __eq__(self, other):
        # Compared up to the last node with rows, and the widest of the two (the arrays
        # can have different shapes, as they grow)
        n = max(self.num_nodes(), other.num_nodes())
        shape = (n, max(self.chromosome_end.shape[1], other.chromosome_end.shape[1]))
        return all(
            np.array_equal(_padded(a, size), _padded(b, size))
            for a, b, size in (
                (self.start, other.start, (n,)),
                (self.end, other.end, (n,)),
                (self.chromosome_start, other.chromosome_start, shape),
                (self.chromosome_end, other.chromosome_end, shape),
            )
        )

    def num_nodes(self):
        # One more than the largest node with rows (0 if none)
        with_rows = np.flatnonzero(self.end)
        return int(with_rows[-1]) + 1 if len(with_rows) else 0

    def _grow(self, node, chromosome):
        # Make the arrays big enough to hold node and chromosome: doubling the number of
        # nodes (so that adding one node at a time takes constant time per node on
        # average), and widening to exactly the chromosome (rare, so copying is fine)
        num_nodes, width = self.chromosome_end.shape
        if node >= num_nodes:
            num_nodes = max(node + 1, 2 * num_nodes)
        shape = (num_nodes, max(width, chromosome + 1))
        self.start = _padded(self.start, (num_nodes,))
        self.end = _padded(self.end, (num_nodes,))
        self.chromosome_start = _padded(self.chromosome_start, shape)
        self.chromosome_end = _padded(self.chromosome_end, shape)

    @staticmethod
    def _check_chromosomes(chromosomes):
        # The arrays are indexed by chromosome, so can't hold negative IDs (which numpy
        # would silently take as counting from the end)
        if len(chromosomes) > 0 and min(chromosomes) < 0:
            raise ValueError(f"Chromosome IDs must be non-negative, not {int(min(chromosomes))}")

    def add(self, node, row, chromosome):
        # Add ``row``, of ``node`` (a non-negative int) on ``chromosome``, which must come
        # after all the rows added so far
        num_nodes, width = self.chromosome_end.shape
        if node >= num_nodes or not 0 <= chromosome < width:  # rare, so checked only here
            self._check_chromosomes((chromosome,))
            self._grow(node, chromosome)
        if self.end[node] == 0:
            self.start[node] = row
        self.end[node] = row + 1
        if self.chromosome_end[node, chromosome] == 0:
            self.chromosome_start[node, chromosome] = row
        self.chromosome_end[node, chromosome] = row + 1

    def add_block(self, nodes, first, chromosomes):
        # Add the rows from ``first`` onwards, of the given nodes (non-negative) on the
        # given chromosomes, as ``add`` does for each, in order
        if len(nodes) == 0:
            return
        self._check_chromosomes(chromosomes)
        max_node, max_chromosome = int(nodes.max()), int(chromosomes.max())
        if max_node >= self.chromosome_end.shape[0] or max_chromosome >= self.chromosome_end.shape[1]:
            self._grow(max_node, max_chromosome)
        rows = np.arange(first, first + len(nodes), dtype=np.int64)
        # For each node, then for each node and chromosome, as flat indexes into views of
        # the 2-D arrays
        cells = nodes.astype(np.int64) * self.chromosome_end.shape[1] + chromosomes
        for index, start, end in (
            (nodes, self.start, self.end),
            (cells, self.chromosome_start.reshape(-1), self.chromosome_end.reshape(-1)),
        ):
            # The first row of each that has no rows yet
            no_row = first + len(nodes)
            starts = np.full(len(end), no_row, dtype=np.int64)
            np.minimum.at(starts, index, rows)
            no_rows_yet = (end == 0) & (starts < no_row)
            start[no_rows_yet] = starts[no_rows_yet]
            np.maximum.at(end, index, rows + 1)

    def renumbered(self, mapping):
        # The index after the nodes are renumbered, with the rows in the same order:
        # node mapping[i] becomes node i (and nodes not in the mapping must have no rows)
        result = _RowRanges()
        num_nodes = max(len(self.end), int(mapping.max()) + 1 if len(mapping) else 0)
        shape = (num_nodes, self.chromosome_end.shape[1])
        result.start = _padded(self.start, (num_nodes,))[mapping]
        result.end = _padded(self.end, (num_nodes,))[mapping]
        result.chromosome_start = _padded(self.chromosome_start, shape)[mapping]
        result.chromosome_end = _padded(self.chromosome_end, shape)[mapping]
        return result

    def span(self, u):
        """
        The first row of node ``u`` (on any chromosome) and one more than its last, as a
        tuple of ints, or (0, 0) if it has none
        """
        # .item() reads a single value as a Python int, much faster than indexing
        ends = self.end
        if not 0 <= u < len(ends):
            return 0, 0
        end = ends.item(u)
        if end == 0:
            return 0, 0
        return self.start.item(u), end

    def range(self, u, chromosome):
        """
        The rows of node ``u`` on ``chromosome``, as a (start, end) tuple ((0, 0) if none).
        Only correct if those rows are adjacent, which the caller must check (with the
        validity flags)
        """
        # This is on the critical path of tracing, so reads single values with .item()
        ends = self.chromosome_end
        if 0 <= u < ends.shape[0] and 0 <= chromosome < ends.shape[1]:
            end = ends.item(u, chromosome)
            if end:
                return self.chromosome_start.item(u, chromosome), end
        return 0, 0

    def chromosomes(self, u):
        """
        The chromosomes of node ``u``'s rows, as a tuple in ascending order
        """
        ends = self.chromosome_end
        if not 0 <= u < ends.shape[0]:
            return ()
        return tuple(c for c in range(ends.shape[1]) if ends.item(u, c))


class BaseTable:
    _RowClass = None
    _non_int64_fieldtypes = types.MappingProxyType({})  # By default all fields are int64
    initial_size = 64  # default
    max_resize = 2**18  # maximum number of rows by which we expand internal storage
    _frozen = None  # Will be overridden during init

    def _create_datastore(self):
        self._datastore = np.empty(
            self.initial_size,
            dtype=[(name, self._non_int64_fieldtypes.get(name, np.int64)) for name in self._RowClass._fields],
        )

    def __init__(self, initial_size=None):
        self._frozen = False
        if initial_size is not None:
            self.initial_size = initial_size
        self._create_datastore()
        # Create a view into the datastore: can be resized without allocating new memory
        self._data = self._datastore[0:0]
        # "Ragged" data is stored separately, as it is of variable length
        self._extra_data = []

    def freeze(self):
        """
        Freeze the table so that it cannot be modified. In future versions, this
        may also shrink the storage required for the table
        """
        self._datastore.setflags(write=False)
        # _data is a view of _datastore created before freezing, so it keeps its own
        # (writeable) flag, which must also be unset
        self._data.setflags(write=False)
        self._frozen = True
        # TODO: use resize(refcheck=False) [dangerous!] to shrink self._datastore to the
        # size of self._data.

    def copy(self):
        copy = self.__class__()
        copy._datastore = self._datastore.copy()
        copy._datastore.setflags(write=True)
        copy._data = copy._datastore[0 : len(self._data)]
        copy._frozen = False
        return copy

    def _check_not_frozen(self):
        if self._frozen:
            raise ValueError(FROZEN_MESSAGE)

    def __setattr__(self, attr, value):
        self._check_not_frozen()
        super().__setattr__(attr, value)
        if attr == "_datastore":
            # Whenever the storage array is replaced, make read-only views of its
            # columns (in-place changes to the storage are seen through these views)
            read_only = value.view()
            read_only.flags.writeable = False
            super().__setattr__("_read_only_columns", {name: read_only[name] for name in read_only.dtype.names})

    def __eq__(self, other):
        if len(self) != len(other):
            return False
        return np.all(self._data == other._data) and self._extra_data == other._extra_data

    def __getitem__(self, index):
        # .tolist() converts the values to Python scalars (ints and floats), which is
        # both faster than unpacking a numpy row, and gives row objects that print nicely
        return self._RowClass(*self._data[index].tolist())

    def clear(self):
        """
        Deletes all rows in this table.
        """
        self._create_datastore()
        self._data = self._datastore[0:0]

    def _expand_datastore(self):
        old = self._datastore
        try:
            self._datastore = np.empty_like(
                self._datastore,
                # Double and add one, so that a table preallocated with 0 rows can grow
                shape=min(2 * len(self._datastore) + 1, len(self._datastore) + self.max_resize),
            )
        except MemoryError:
            # should try dumping the table to disk here, I suppose?
            raise
        self._datastore[0 : len(old)] = old
        logging.debug(f"preallocated space for {len(self._datastore) - len(old)} new rows")
        # Hopefully force garbage collection of old array: won't work not if the user
        # has a variable accessing the old array
        del old

    def _append_rows(self, rows, extra_data=None):
        """
        Append many rows at once, given as a structured array of this table's columns
        (e.g. some rows of another table of the same class, with node IDs mapped), and,
        for a table with extra data, a list of each row's extra data. This is for table
        code that copies many rows, as whole columns rather than row by row. Like
        ``add_row``, no checks are made: the new rows are checked by the next
        ``validate()``. Returns the ID of the first new row.
        """
        self._check_not_frozen()
        start = len(self._data)
        end = start + len(rows)
        if len(self._datastore) < end:
            datastore = np.empty_like(self._datastore, shape=max(end, 2 * len(self._datastore) + 1))
            datastore[:start] = self._data
            self._datastore = datastore
        self._datastore[start:end] = rows
        self._data = self._datastore[0:end]
        if extra_data is not None:
            self._extra_data.extend(extra_data)
        return start

    def __len__(self):
        return len(self._data)

    def _column(self, name):
        """
        Return a read-only view of the named column. Columns are read-only because
        editing them directly would bypass the table's indexes and validity flags
        (e.g. ``iedges.child[0] = 2`` would leave ``ids_for_child()`` returning the
        wrong iedges). Code in this library that needs to edit a column should use
        ``self._data[name]``, and then update any indexes and flags.

        For speed, this slices a read-only view of the whole column in the storage
        array, which is only created when the storage array is replaced (see
        ``__setattr__``), rather than setting the read-only flag on every access.
        """
        return self._read_only_columns[name][: len(self._data)]

    @property
    def _num_preallocated_rows(self):
        return len(self._datastore)

    def __str__(self):
        headers, rows = self._text_header_and_rows(limit=20)
        unicode = tskit.util.unicode_table(rows, header=headers, row_separator=False)
        # hack to change hardcoded package name
        newstr = []
        linelen_unicode = unicode.find("\n")
        assert linelen_unicode != -1
        for line in unicode.split("\n"):
            if "skipped (tskit" in line:
                line = line.replace("skipped (tskit", f"skipped ({__package__}")
                if len(line) > linelen_unicode:
                    line = line[: linelen_unicode - 1] + line[-1]
            newstr.append(line)
        return "\n".join(newstr)

    def _text_header_and_rows(self, limit=None):
        headers = ("id",)
        headers += tuple(k for k in self._RowClass._fields if k != "_")
        rows = []
        row_indexes = truncate_rows(len(self), limit)
        for j in row_indexes:
            if j == -1:
                rows.append(f"__skipped__{len(self) - limit}")
            else:
                row = self[j]
                rows.append([str(j)] + [f"{x}" for x in row])
        return headers, rows

    def _repr_html_(self):
        """
        Called e.g. by jupyter notebooks to render tables
        """
        from . import _print_options  # pylint: disable=import-outside-toplevel

        headers, rows = self._text_header_and_rows(limit=_print_options["max_lines"])
        html = tskit.util.html_table(rows, header=headers)
        return html.replace("tskit.set_print_options", f"{__package__}.set_print_options")

    @staticmethod
    def to_dict(obj):
        try:
            return obj._asdict()
        except AttributeError:
            try:
                return dataclasses.asdict(obj)
            except TypeError:
                pass
        return obj


class BaseExtraTable(BaseTable):
    """
    A table that has extra data associated with each row (e.g. metadata)
    that can't be stored in the main numpy data array because it is ragged.
    Most tables will have metadata, so we define this be default
    """

    _extra_names = ("metadata",)

    def _create_datastore(self):
        self._datastore = np.empty(
            self.initial_size,
            dtype=[
                (name, self._non_int64_fieldtypes.get(name, np.int64))
                for name in self._RowClass._fields
                if name not in self._extra_names
            ],
        )

    def __init__(self, initial_size=None):
        super().__init__(initial_size=initial_size)
        # list of lists containing the extra data in order declared in the RowClass
        self._extra_data = []
        self._extra_data_cols = {name: i for i, name in enumerate(self._extra_names)}

    def copy(self):
        copy = super().copy()
        copy._extra_data = [row.copy() for row in self._extra_data]
        return copy

    def clear(self):
        super().clear()
        self._extra_data = []

    def __getitem__(self, index):
        return self._RowClass(*self._data[index].tolist(), *self._extra_data[index])


_iedge_table_serials = itertools.count()  # a new number for each iedge table (see IEdgeTable.clear)


class _Validity:
    """
    The record of which validity flags hold for a table, shared by the tables that have
    flags (iedges and mutations): the flags guaranteed for its first ``_num_validated``
    rows (its validated rows), and so for the whole table once all its rows are validated.
    A table can also have flags derived from its index (see ``_derived_flags``), which
    always hold for all its rows.
    """

    def _derived_flags(self):
        return ValidityFlags.NONE

    @property
    def validity_flags(self):
        """
        The :class:`~giglib.ValidityFlags` guaranteed for the whole table (see
        :ref:`sec_validation`). Adding a row removes the flags (other than any kept up to
        date as rows are added), until :meth:`~giglib.Tables.validate` checks the new rows.
        """
        # Internally, _flags are guaranteed for the first _num_validated rows
        return ValidityFlags(self._flags if self._num_validated == len(self) else 0) | self._derived_flags()

    @validity_flags.setter
    def validity_flags(self, value):
        self._flags = ValidityFlags(value)
        self._num_validated = len(self)

    @property
    def num_validated(self):
        """
        The number of :ref:`validated rows<sec_validation_validated_rows>`: the first
        rows of the table, which were checked when :meth:`~giglib.Tables.validate` was
        last called (or marked as valid with :meth:`set_bitflag`). Rows added since then
        are not validated. Some methods, such as :meth:`~giglib.tables.IEdgeTable.ids_for_child`, only need the
        rows they read to be validated.
        """
        return self._num_validated

    def set_bitflag(self, flags):
        """
        Mark the given validity flags as guaranteed for the whole table, including any
        rows added since it was last validated. The flags are trusted without being
        checked, so this avoids the cost of checking (see :ref:`sec_validation_choosing`).
        To check them instead, use :meth:`~giglib.Tables.validate`.

        :param int flags: One or more :class:`~giglib.ValidityFlags`, combined using ``|``
        """
        self.validity_flags = self.validity_flags | flags

    def unset_bitflag(self, flags):
        """
        Mark the given validity flags as no longer guaranteed for this table.

        :param int flags: One or more :class:`~giglib.ValidityFlags`, combined using ``|``
        """
        self._flags &= ~flags

    def has_all_bitflags(self, flags):
        """
        Check whether this table is guaranteed to satisfy *all* of the given validity
        flags. For example,
        ``iedges.has_all_bitflags(ValidityFlags.IEDGES_FOR_CHILD_ADJACENT | ValidityFlags.IEDGES_INTERVALS)``
        returns ``True`` only if both flags are set. Passing ``0`` (no flags) returns ``True``.

        :param int flags: One or more :class:`~giglib.ValidityFlags`, combined using ``|``
        :return: ``True`` if every bit in ``flags`` is set for this table, otherwise ``False``
        :rtype: bool
        """
        return (self.validity_flags & flags) == flags


class IEdgeTable(_Validity, BaseTable):
    """
    A table containing the iedges. This contains more complex logic than other
    GIG tables as we want to store and check various forms of
    :ref:`validity<sec_python_api_tables_validity>`, so that we can run algorithms
    directly on the tables rather than on a frozen GIG. For example, the
    :meth:`ids_for_child` method requires
    :data:`~giglib.ValidityFlags.IEDGES_FOR_CHILD_ADJACENT` to be true.
    """

    _RowClass = IEdgeTableRow
    _non_int64_fieldtypes = types.MappingProxyType(
        {
            "child_chromosome": np.int16,  # Save some space
            "parent_chromosome": np.int16,  # Save some space
        }
    )

    # define each property by hand, for speed
    @property
    def child_left(self):
        return self._column("child_left")

    @property
    def child_right(self):
        return self._column("child_right")

    @property
    def parent_left(self):
        return self._column("parent_left")

    @property
    def parent_right(self):
        return self._column("parent_right")

    @property
    def child(self):
        return self._column("child")

    @property
    def parent(self):
        return self._column("parent")

    @property
    def child_chromosome(self):
        return self._column("child_chromosome")

    @property
    def parent_chromosome(self):
        return self._column("parent_chromosome")

    @property
    def edge(self):
        return self._column("edge")

    def __init__(self, initial_size=None):
        super().__init__(initial_size=initial_size)
        self.clear()

    def copy(self):
        """
        Returns an unfrozen deep copy of this table
        """
        copy = super().copy()
        copy._flags = self._flags
        copy._num_validated = self._num_validated
        copy._nodes_version = self._nodes_version
        copy._child_rows = self._child_rows.copy()
        return copy

    def clear(self):
        """
        Deletes all rows in this table.
        """
        # The index of the rows of each child (see sec_design_indexes)
        self._child_rows = _RowRanges()
        super().clear()
        self.validity_flags = ValidityFlags.IEDGES_ALL  # an empty table satisfies all the requirements
        # A new serial number whenever the table is created or cleared, so that the
        # mutations can tell whether the iedges they were checked against have been
        # replaced (see Tables.validate)
        self._serial = next(_iedge_table_serials)
        # The version of the node table that the node-time flags were checked against
        # (see Tables.validate)
        self._nodes_version = None

    def _require_traceable(self, u):
        """
        Raise a ValueError unless the iedges of child ``u`` can be used to trace its
        lineage (as in :meth:`id_for_child_at`)
        """
        self._require_traceable_flags()
        self._require_validated_for_child(u)

    def _require_traceable_flags(self):
        """
        The flags of :meth:`_require_traceable`, which hold for the whole table (or for its
        validated rows), so a lineage traced through many nodes need only check them once,
        and then that the iedges of each node are validated rows
        """
        self._require_flags(
            ValidityFlags.IEDGES_WITHIN_CHILD_SORTED | ValidityFlags.IEDGES_FOR_CHILD_NONOVERLAPPING,
            "Cannot use this method unless the iedges of each child are adjacent, ordered by chromosome and "
            "then by left position, and non-overlapping",
        )

    def _require_flags(self, flags, message):
        if (self._flags & flags) != flags:
            raise ValueError(message)

    def _require_flags_for_child(self, u, flags, message):
        """
        Raise a ValueError unless the given flags hold for all the iedges of child
        ``u``: either because they hold for the whole table, or because they hold for
        the validated rows, which include all of ``u``'s iedges. (The index of iedges
        for each child gives the last row of ``u``, even if its rows are not adjacent.)
        """
        self._require_flags(flags, message)
        self._require_validated_for_child(u)

    def _require_validated_for_child(self, u):
        """
        Raise a ValueError unless all the iedges of child ``u`` are validated rows
        """
        if self._num_validated < len(self):
            if self._child_rows.span(u)[1] > self._num_validated:
                raise ValueError(
                    f"The iedges of node {u} include rows that have not been validated: call tables.validate() first"
                )

    def __eq__(self, other):
        if self.validity_flags != other.validity_flags or self._child_rows != other._child_rows:
            return False
        return super().__eq__(other)

    def _range_for_child(self, u, chromosome):
        # The rows of child u on chromosome (see _RowRanges.range)
        return self._child_rows.range(u, chromosome)

    def add_row(
        self,
        child,
        parent,
        *,
        child_left=None,
        child_right=None,
        parent_left=None,
        parent_right=None,
        child_chromosome=0,
        parent_chromosome=0,
        edge=NULL,
    ) -> int:
        """
        The canonical way to add data to an IEdgeTable. All the values must be
        integers (a ``ValueError`` is raised otherwise), but no other checks are made
        when adding a row: call :meth:`~giglib.Tables.validate` afterwards to check that the
        iedges satisfy the requirements of a GIG (see :ref:`sec_validation`).

        :param int child: The ID of the child node
        :param int parent: The ID of the parent node
        :param int child_left: The left (inclusive) position of the interval, in the
            child's coordinates. This and the other coordinates must be given by
            keyword. If ``None`` (default), this is 0.
        :param int child_right: The right (exclusive) position of the interval, in the
            child's coordinates. If ``None`` (default), this is 1, as for the default
            sequence length in msprime, so that ``add_row(c, p)`` can be used to build
            simple examples. It must be given if ``child_left`` is given. These defaults
            may change if lengths are stored for each chromosome (see
            https://github.com/hyanwong/giglib/issues/158).
        :param int parent_left: The position in the parent's coordinates corresponding
            to ``child_left``. If ``parent_left > parent_right``, the interval is
            inverted. If ``parent_left`` and ``parent_right`` are both ``None``
            (default), they are taken to be the same as ``child_left`` and
            ``child_right``, i.e. the interval is inherited without being moved or
            inverted. Either both or neither must be given.
        :param int parent_right: The position in the parent's coordinates corresponding
            to ``child_right`` (see ``parent_left``)
        :param int child_chromosome: The chromosome in the child's genome (default 0)
        :param int parent_chromosome: The chromosome in the parent's genome (default 0)
        :param int edge: An optional edge ID (default: ``NULL``, i.e. -1)
        :return: The row ID of the newly added row

        For example:

        .. code-block::

            # Child c inherits positions 0 to 100 of parent p unchanged
            new_id = iedges.add_row(c, p, child_right=100)
            # Child c inherits an inverted copy of parent positions 50 to 100
            new_id = iedges.add_row(
                c,
                p,
                child_left=100,
                child_right=150,
                parent_left=100,
                parent_right=50,
            )
        """
        self._check_not_frozen()
        if child_right is None:
            if child_left is not None:
                raise ValueError("child_right must be given if child_left is given")
            child_right = 1
        if child_left is None:
            child_left = 0
        if parent_left is None and parent_right is None:
            parent_left, parent_right = child_left, child_right
        elif parent_left is None or parent_right is None:
            raise ValueError("Either both or neither of parent_left and parent_right must be given")
        values = (
            child,
            parent,
            child_left,
            child_right,
            parent_left,
            parent_right,
            child_chromosome,
            parent_chromosome,
            edge,
        )
        # Check before storing, as numpy silently converts floats to integers on assignment
        for val in values:
            if int(val) != val:
                raise ValueError(f"Iedge data must be integers, not {val!r}")
        num_rows = len(self._data)
        if len(self._datastore) == num_rows:
            self._expand_datastore()
        self._datastore[num_rows] = values
        # The new row is not yet checked, so the table loses its validity flags until
        # Tables.validate() is called (which then only needs to check the new rows)
        # Index keys are Python ints, even if e.g. numpy integers were passed in
        child = int(child)
        if child < 0:
            raise ValueError(f"Iedge child IDs must be non-negative, not {child}")
        self._child_rows.add(child, num_rows, int(child_chromosome))
        # expand the visible data array
        self._data = self._datastore[0 : num_rows + 1]

        return num_rows

    def _append_rows(self, rows, extra_data=None):
        # Checked before the rows are added, so that an error leaves the table unchanged
        if len(rows) > 0 and rows["child"].min() < 0:
            raise ValueError(f"Iedge child IDs must be non-negative, not {int(rows['child'].min())}")
        _RowRanges._check_chromosomes(rows["child_chromosome"])
        start = super()._append_rows(rows, extra_data)
        self._child_rows.add_block(self._data["child"][start:], start, self._data["child_chromosome"][start:])
        return start

    def _from_tskit(self, kwargs):
        new_kw = {}
        for side in ("left", "right"):
            if side in kwargs:
                new_kw["child_" + side] = new_kw["parent_" + side] = kwargs[side]
        new_kw.update(kwargs)
        return new_kw

    def append(self, obj) -> int:
        """
        Append a row to an IEdgeTable taking the named attributes of the passed-in
        object to populate the row. If a `left` field is present in the object,
        is it placed in the ``parent_left`` and ``child_left`` attributes of this
        row (and similarly for a ``right`` field). This allows tskit conversion.

        This is slower than calling :meth:`add_row` directly, which is recommended
        if you require efficiency.
        """
        kwargs = self._from_tskit(self.to_dict(obj))
        return self.add_row(
            **{k: v for k, v in kwargs.items() if k in self._RowClass._fields},
        )

    def squash(self):
        """
        Merge adjacent iedges, in place. Two iedges are merged if they have the same
        child, parent, chromosomes and edge ID, the same orientation (i.e. both or
        neither are inversions), and if the second starts where the first ends, in both
        the child's and the parent's coordinates. So e.g. iedges inheriting child
        positions 0 to 5 and 5 to 8 from parent positions 10 to 15 and 15 to 18 become a
        single iedge inheriting child positions 0 to 8 from parent positions 10 to 18.
        This does not change the ancestry that the iedges describe, so the validity
        flags are kept.

        This requires the iedges for each child to be adjacent, and in order of
        chromosome and then position, e.g. as after :meth:`~giglib.Tables.sort`
        (i.e. the :data:`~giglib.ValidityFlags.IEDGES_WITHIN_CHILD_SORTED` flags).
        """
        self._squash()

    def _squash(self, mergeable=None):
        """
        As :meth:`squash`, but only merging the rows for which ``mergeable`` (a boolean
        array, one value per row) is True, if given
        """
        self._check_not_frozen()
        if not self.has_all_bitflags(ValidityFlags.IEDGES_WITHIN_CHILD_SORTED):
            raise ValueError(
                "Squashing requires the iedges for each child to be adjacent, and ordered by chromosome and "
                "position (e.g. by sorting the tables)"
            )
        data = self._data
        if len(data) == 0:
            return
        # Whether each iedge continues the one before it (as whole columns, for speed).
        # Orientation is compared by sign, rather than by multiplying the spans, which could
        # overflow for very large coordinates
        is_inversion = (data["parent_right"] < data["parent_left"]) != (data["child_right"] < data["child_left"])
        continues = np.zeros(len(data), dtype=bool)
        continues[1:] = (
            (data["child"][1:] == data["child"][:-1])
            & (data["parent"][1:] == data["parent"][:-1])
            & (data["child_chromosome"][1:] == data["child_chromosome"][:-1])
            & (data["parent_chromosome"][1:] == data["parent_chromosome"][:-1])
            & (data["edge"][1:] == data["edge"][:-1])
            & (is_inversion[1:] == is_inversion[:-1])
            & (data["child_left"][1:] == data["child_right"][:-1])
            & (data["parent_left"][1:] == data["parent_right"][:-1])
        )
        if mergeable is not None:
            continues[1:] &= mergeable[1:] & mergeable[:-1]
        if not np.any(continues):
            return
        # Each run of iedges that continue each other becomes its first iedge, extended
        # to the end of its last
        first = np.flatnonzero(~continues)
        last = np.append(first[1:] - 1, len(data) - 1)
        merged = data[first]  # (a copy)
        merged["child_right"] = data["child_right"][last]
        merged["parent_right"] = data["parent_right"][last]
        flags, nodes_version = self.validity_flags, self._nodes_version
        self.clear()
        self._append_rows(merged)
        # merging adjacent iedges keeps all the guarantees
        self.validity_flags, self._nodes_version = flags, nodes_version

    def edges_exist_for_child(self, u, *, chromosome=None):
        if chromosome is None:
            start, end = self._child_rows.span(u)
            return end > start
        return chromosome in self.chromosomes_as_child(u)

    def ids_for_child(self, u, *, chromosome=None):
        """
        Return all the iedge ids for a child. If chromosome is not None, return
        only the iedge IDs for that chromosome.

        .. note::
            The returned IDs are only guaranteed to be ordered by left position if
            :data:`~giglib.ValidityFlags.IEDGES_FOR_CHILD_SECONDARY_ORDER_LEFT_ASC` is set.

        :param int u: The child ID
        :param int chromosome: The chromosome number. If ``None`` (default), ruturn
            all the iedge IDs for the child, sorted by chromosome.

        :return: A numpy array of iedge IDs
        :raises ValueError: If the iedges for a child are not adjacent in the table,
            or not ordered by chromosome (as these flags are needed for this child's
            iedges, it is enough for them to be among the
            :ref:`validated rows<sec_validation_validated_rows>`)
        """
        self._require_flags_for_child(
            u,
            ValidityFlags.IEDGES_FOR_CHILD_ADJACENT | ValidityFlags.IEDGES_FOR_CHILD_PRIMARY_ORDER_CHR_ASC,
            "Cannot use this method unless iedges have adjacent child IDs and are ordered by chromosome",
        )
        if chromosome is None:
            return np.arange(*self._child_rows.span(u))
        return np.arange(*self._range_for_child(u, chromosome))

    def id_for_child_at(self, u, position, *, chromosome=0):
        """
        Return the ID of the iedge above child ``u`` whose child interval contains
        ``position`` (on the given chromosome of ``u``), found by bisection, or
        ``NULL`` (i.e. -1) if ``u`` has no parent at that position.

        :param int u: The child ID
        :param int position: The position, in ``u``'s coordinates
        :param int chromosome: The chromosome of ``u`` (default 0)
        :raises ValueError: If the iedges of ``u`` are not adjacent, ordered by chromosome
            and then by left position, and non-overlapping, as bisection needs (it is
            enough for these flags to hold for the
            :ref:`validated rows<sec_validation_validated_rows>`, if they include all of
            ``u``'s iedges)
        """
        self._require_traceable(u)
        return self._id_for_child_at(u, position, chromosome)

    def _id_for_child_at(self, u, position, chromosome):
        # As id_for_child_at(), without its checks
        start, end = self._range_for_child(u, chromosome)
        if start == end:
            return NULL
        j = start + int(np.searchsorted(self.child_left[start:end], position, side="right")) - 1
        if j >= start and position < self.child_right[j]:
            return j
        return NULL

    def max_pos_as_child(self, u, *, chromosome=None):
        """
        Return the maximum child position of the iedges for child ``u`` on the given
        chromosome, or on any of its chromosomes if ``chromosome`` is ``None``.
        Returns None if there are no such iedges.

        This is fast because it relies on the iedges for each child being sorted
        and nonoverlapping (:data:`~giglib.ValidityFlags.IEDGES_WITHIN_CHILD_SORTED`
        and :data:`~giglib.ValidityFlags.IEDGES_FOR_CHILD_NONOVERLAPPING`), and raises
        an error unless both flags are set, at least for the
        :ref:`validated rows<sec_validation_validated_rows>`, which must include all
        the iedges of ``u``.

        .. note::
            This does not look at edges for which this node is a parent,
            so e.g. root nodes may not have a maximum position defined
        """
        self._require_flags_for_child(
            u,
            ValidityFlags.IEDGES_WITHIN_CHILD_SORTED | ValidityFlags.IEDGES_FOR_CHILD_NONOVERLAPPING,
            "Cannot use this method unless iedges for a child are adjacent, "
            "nonoverlapping, and ordered by chromosome then position",
        )
        chromosomes = self.chromosomes_as_child(u) if chromosome is None else [chromosome]
        ends = [self._range_for_child(u, c)[1] for c in chromosomes]
        # The last row on each chromosome has its largest position (as the rows are sorted)
        return max((self[end - 1].child_max for end in ends if end > 0), default=None)

    def min_pos_as_child(self, u, *, chromosome=None):
        """
        Return the minimum child position of the iedges for child ``u`` on the given
        chromosome, or on any of its chromosomes if ``chromosome`` is ``None``.
        Returns None if there are no such iedges.

        This is fast because it relies on the iedges for each child being sorted
        and nonoverlapping (:data:`~giglib.ValidityFlags.IEDGES_WITHIN_CHILD_SORTED`
        and :data:`~giglib.ValidityFlags.IEDGES_FOR_CHILD_NONOVERLAPPING`), and raises
        an error unless both flags are set, at least for the
        :ref:`validated rows<sec_validation_validated_rows>`, which must include all
        the iedges of ``u``.

        .. note::
            This does not look at edges for which this node is a parent,
            so e.g. root nodes may not have a minimum position defined
        """
        self._require_flags_for_child(
            u,
            ValidityFlags.IEDGES_WITHIN_CHILD_SORTED | ValidityFlags.IEDGES_FOR_CHILD_NONOVERLAPPING,
            "Cannot use this method unless iedges for a child are adjacent, "
            "nonoverlapping, and ordered by chromosome then position",
        )
        chromosomes = self.chromosomes_as_child(u) if chromosome is None else [chromosome]
        ranges = [self._range_for_child(u, c) for c in chromosomes]
        # The first row on each chromosome has its smallest position (as the rows are sorted)
        return min((self[start].child_min for start, end in ranges if end > start), default=None)

    def chromosomes_as_child(self, u):
        """
        Return the chromosome IDs of node ``u`` that it inherits from its parents,
        i.e. those with iedges above ``u``, as a tuple in ascending order. Chromosomes
        of ``u`` which are not traced by any iedge above it (e.g. all the chromosomes
        of a root) are not included.

        :param int u: The node ID
        :return: The chromosome IDs, in ascending order
        :rtype: tuple(int)
        """
        # The index records each chromosome with rows, whether or not they are adjacent
        return self._child_rows.chromosomes(u)


class NodeTable(BaseExtraTable):
    """
    A table containing the nodes with their times
    """

    _RowClass = NodeTableRow
    _non_int64_fieldtypes = types.MappingProxyType({"time": np.float64, "flags": np.uint32})

    def __init__(self, initial_size=None):
        super().__init__(initial_size=initial_size)
        self._changed()

    def _changed(self):
        """
        Record that existing rows have been changed or removed (adding rows does not
        count). The iedges table records the version of the node table that its
        node-time flags were checked against, so that they are checked again if the
        node table has changed since (see :meth:`~giglib.Tables.validate`).
        """
        self._version = next(_node_table_versions)

    def clear(self):
        super().clear()
        self._changed()

    def copy(self):
        # The copy has its own version (it may be changed independently of this table)
        return super().copy()

    # define each property by hand, for speed
    @property
    def time(self) -> npt.NDArray[np.float64]:
        return self._column("time")

    @property
    def flags(self) -> npt.NDArray[np.uint32]:
        return self._column("flags")

    @property
    def individual(self):
        return self._column("individual")

    def add_row(self, time, *, flags=None, individual=None, metadata=None) -> int:
        """
        The canonical way to add data to a NodeTable

        :param float time: The time of the node. This can be ``math.inf`` (or ``np.inf``),
            for a root of unknown age, older than every other node (e.g. a common ancestor
            of a simulation's founders, through which they are homologous). Such a node can
            only be a root, and the times of any mutations above it are unknown. A tree
            sequence can't have infinite times, so they must be replaced when converting to
            one (see :meth:`~giglib.Graph.to_tree_sequence`)
        :param int flags: The flags for this node, e.g. ``giglib.NODE_IS_SAMPLE``
            (default: ``None``, treated as 0). This and the other arguments must be
            given by keyword, e.g. ``nodes.add_row(0, flags=NODE_IS_SAMPLE)``, partly
            because the equivalent in tskit takes ``flags`` before ``time``.
        :param int individual: The ID of the individual to which this node belongs
            (default: ``None``, treated as ``NULL``, i.e. no individual)
        :param metadata: Any metadata for this node (default: ``None``)
        :return: The row ID of the newly added row

        Example:
            new_id = nodes.add_row(0, flags=NODE_IS_SAMPLE)
        """
        self._check_not_frozen()
        if flags is None:
            flags = 0
        if individual is None:
            individual = NULL

        num_rows = len(self._data)
        if len(self._datastore) == num_rows:
            self._expand_datastore()
        self._datastore[num_rows] = (time, flags, individual)
        self._extra_data.append([metadata])
        self._data = self._datastore[0 : len(self._data) + 1]
        return num_rows

    def append(self, obj) -> int:
        return self.add_row(**{k: v for k, v in self.to_dict(obj).items() if k in self._RowClass._fields})

    def __setitem__(self, index, row):
        """
        Replace an existing row, e.g. to change a node's flags:
        ``nodes[u] = nodes[u]._replace(flags=NODE_IS_SAMPLE)``. As for _tskit_'s tables.
        If the node's time changes, the requirements that depend on node times are
        checked again by the next :meth:`~giglib.Tables.validate` (see
        :ref:`sec_validation`). Changing whether a node is a map node
        (:data:`~giglib.NODE_HAS_RECOMBINATION_RATE`), or replacing any row of a map node,
        also counts as changing the table, so that maps read from it are read again.
        Metadata is stored as given, not copied, so it should be changed by replacing the
        row with new metadata, not by changing the stored object in place (which can't be
        seen as a change).

        :param int index: The ID of the row to replace
        :param NodeTableRow row: The new row
        """
        self._check_not_frozen()
        if not 0 <= index < len(self):
            raise IndexError(f"Node {index} is not in the table")
        # Converted in full before anything is changed, so that if any field can't be
        # stored (e.g. an individual ID too large for the column), the row is unchanged
        new = np.array((row.time, row.flags, row.individual), dtype=self._data.dtype)
        old_flags = self._data[index]["flags"]
        changed = new["time"] != self._data[index]["time"]
        # (A map node's metadata is not compared with the old, which may be the same object,
        # changed in place)
        if (old_flags | new["flags"]) & NODE_HAS_RECOMBINATION_RATE:
            changed = True
        self._data[index] = new
        self._extra_data[index] = [row.metadata]
        if changed:
            self._changed()

    def filter(self, flags=None, time=None, *, candidates=None):
        """
        Return the IDs of nodes matching all the given criteria.

        :param int flags: If not ``None``, only return nodes for which *all* the
            bits in ``flags`` are set, e.g. ``flags=giglib.NODE_IS_SAMPLE``
            returns sample nodes.
        :param time: If not ``None``, only return nodes at this time. This can be
            a single number, in which case node times must be exactly equal to this
            value, or a ``(start, end)`` pair, in which case node times must satisfy
            ``start <= time < end``.
        :param numpy.ndarray candidates: If not ``None``, an array of node IDs
            to filter, rather than all the nodes in the table (mainly for internal use).
        :return: An array of matching node IDs, in the same order as ``candidates``
            (i.e. increasing order, if ``candidates`` is ``None``)
        :rtype: numpy.ndarray
        """
        ids = np.arange(len(self), dtype=np.int64) if candidates is None else np.asarray(candidates)
        if flags is not None:
            ids = ids[(self.flags[ids] & flags) == flags]
        if time is not None:
            times = self.time[ids]
            if np.ndim(time) == 0:
                ids = ids[times == time]
            else:
                start, end = time
                if start > end:
                    raise ValueError("time interval must have start <= end")
                ids = ids[np.logical_and(times >= start, times < end)]
        return ids


class IndividualTable(BaseExtraTable):
    _RowClass = IndividualTableRow
    _non_int64_fieldtypes = types.MappingProxyType({"flags": np.uint32})
    _extra_names = ("location", "parents", "metadata")

    @property
    def flags(self) -> npt.NDArray[np.uint32]:
        return self._column("flags")

    @property
    def parents(self):
        idx = self._extra_data_cols["parents"]
        return [row[idx] for row in self._extra_data]

    def add_row(self, *, flags=None, location=None, parents=None, metadata=None) -> int:
        """
        Add an individual to the table.

        :param int flags: The flags for this individual (default: ``None``, treated as 0)
        :param location: The location of this individual, as a sequence of numbers
            (default: ``None``, meaning no location). This is stored as a tuple of
            floats, which is empty if there is no location, as in _tskit_.
        :param parents: The IDs of the parents of this individual, as a sequence of
            integers (default: ``None``, meaning no parents). This is stored as a tuple
            of ints, which is empty if there are no parents, as in _tskit_.
        :param metadata: Any metadata for this individual (default: ``None``)
        :return: The ID of the newly added individual
        :rtype: int
        """
        self._check_not_frozen()
        if flags is None:
            flags = 0
        # Store sequences (e.g. numpy arrays from tskit) as tuples of Python numbers, so
        # that rows compare equal by value, and print nicely
        location = () if location is None else tuple(float(x) for x in location)
        parents = () if parents is None else tuple(int(x) for x in parents)
        num_rows = len(self._data)
        if len(self._datastore) == num_rows:
            self._expand_datastore()
        self._datastore[num_rows] = (flags,)
        self._extra_data.append([location, parents, metadata])
        self._data = self._datastore[0 : len(self._data) + 1]
        return num_rows

    def append(self, obj) -> int:
        return self.add_row(**{k: v for k, v in self.to_dict(obj).items() if k in self._RowClass._fields})


class ProvenanceTable(BaseExtraTable):
    """
    A table of provenance records, which say how the tables were made, one for each
    operation recorded (see :ref:`sec_usage_provenance`). As in _tskit_, each row has a
    ``timestamp`` and a ``record``, both strings: the record is JSON, normally made by
    :func:`giglib.provenance.make_record`, but it isn't checked. Like metadata, provenance
    describes the tables, and is never checked against them.
    """

    _RowClass = ProvenanceTableRow
    _extra_names = ("timestamp", "record")

    def add_row(self, record, *, timestamp=None) -> int:
        """
        Add a provenance record to the table.

        :param str record: The record (a JSON string, e.g. made by
            :func:`giglib.provenance.make_record`)
        :param str timestamp: When the operation recorded happened, as an ISO 8601 string
            (default: ``None``, meaning now)
        :return: The ID of the newly added row
        :rtype: int
        """
        self._check_not_frozen()
        if timestamp is None:
            timestamp = provenance.timestamp()
        if not isinstance(record, str) or not isinstance(timestamp, str):
            raise TypeError("A provenance record and its timestamp must be strings")
        num_rows = len(self._data)
        if len(self._datastore) == num_rows:
            self._expand_datastore()
        self._extra_data.append([timestamp, record])
        self._data = self._datastore[0 : num_rows + 1]
        return num_rows

    def append(self, obj) -> int:
        row = self.to_dict(obj)
        return self.add_row(row["record"], timestamp=row["timestamp"])


class MutationTable(_Validity, BaseExtraTable):
    """
    A table of mutations. Each mutation lies above a node, at a single position in
    that node's own coordinates (there is no sites table). See
    :ref:`sec_design_mutations` for the design.

    Mutations for the same node must be adjacent in the table, and ordered by
    chromosome then position, for :meth:`ids_for_node` to work: :meth:`~giglib.Tables.sort`
    puts mutations into this order. Mutations at the same node, chromosome and
    position are assumed to have occurred in table order.
    """

    _RowClass = MutationTableRow
    _non_int64_fieldtypes = types.MappingProxyType({"chromosome": np.int16, "time": np.float64, "flags": np.uint32})
    _extra_names = ("derived_state", "metadata")

    def __init__(self, initial_size=None):
        super().__init__(initial_size=initial_size)
        self._reset_index()
        self._reset_flags()

    def _reset_flags(self):
        # An empty table satisfies all the requirements (the order is kept by the index)
        self.validity_flags = ValidityFlags.MUTATIONS_ALL & ~ValidityFlags.MUTATIONS_WITHIN_NODE_SORTED
        # What the flags that depend on other tables were checked against: the version of
        # the node table, and the iedge table's serial number and number of rows (as adding
        # iedges can give a mutation a younger parent). See Tables.validate.
        self._nodes_version = None
        self._iedges_seen = None

    def _derived_flags(self):
        # The order of the mutations is recorded by the index, as rows are added
        return ValidityFlags.MUTATIONS_WITHIN_NODE_SORTED if self._node_ranges_valid else ValidityFlags.NONE

    def _reset_index(self):
        # The index of the rows of each node (see sec_design_indexes). It is only
        # meaningful if the mutations are grouped by node and ordered by chromosome then
        # position, which is recorded, as rows are added, in ``_node_ranges_valid``
        self._node_rows = _RowRanges()
        self._node_ranges_valid = True

    @staticmethod
    def _check_nodes(nodes):
        # The index is an array indexed by node ID, so can't hold negative IDs
        if len(nodes) > 0 and nodes.min() < 0:
            raise ValueError(f"Mutation node IDs must be non-negative, not {int(nodes.min())}")

    @staticmethod
    def _check_mark(flags, derived_state):
        # A mark changes no base, so has no derived state (an empty one would otherwise
        # be a deletion)
        if flags & MUTATION_IS_MARK and derived_state != "":
            raise ValueError(f"A mark changes no base, so its derived_state must be empty, not {derived_state!r}")

    def _index_row(self, node, chromosome, position, row):
        # Add ``row`` to the index, recording whether it keeps the order (as _index_rows
        # does for many rows: this is quicker for one)
        if self._node_ranges_valid and row > 0:
            data = self._data
            prev_node = data["node"].item(row - 1)
            if prev_node == node:
                prev_chrom = data["chromosome"].item(row - 1)
                if chromosome < prev_chrom or (chromosome == prev_chrom and position < data["position"].item(row - 1)):
                    self._node_ranges_valid = False
            elif self._node_rows.span(node)[1] > 0:
                self._node_ranges_valid = False  # mutations for this node are not adjacent
        self._node_rows.add(node, row, chromosome)

    def _index_rows(self, first):
        # Add the rows from ``first`` onwards to the index, recording whether they keep
        # the order (comparing each with the row before it, including row first - 1)
        data = self._data
        self._node_rows.add_block(data["node"][first:], first, data["chromosome"][first:])
        lo = max(first - 1, 0)
        node, chromosome, position = data["node"][lo:], data["chromosome"][lo:], data["position"][lo:]
        if not self._node_ranges_valid or len(node) < 2:
            return
        same_node = node[1:] == node[:-1]
        backwards = (chromosome[1:] < chromosome[:-1]) | (
            (chromosome[1:] == chromosome[:-1]) & (position[1:] < position[:-1])
        )
        # A node's rows are not adjacent if a run of them starts after its first row
        run_starts = lo + 1 + np.flatnonzero(~same_node)
        later_run = self._node_rows.start[node[1:][~same_node]] < run_starts
        if np.any(same_node & backwards) or np.any(later_run):
            self._node_ranges_valid = False

    def _append_rows(self, rows, extra_data=None):
        # Checked before the rows are added, so that an error leaves the table unchanged
        self._check_nodes(rows["node"])
        _RowRanges._check_chromosomes(rows["chromosome"])
        state_col = self._extra_data_cols["derived_state"]
        for i in np.flatnonzero(rows["flags"] & MUTATION_IS_MARK).tolist():
            self._check_mark(int(rows["flags"][i]), extra_data[i][state_col])
        start = super()._append_rows(rows, extra_data)
        self._index_rows(start)
        return start

    def _rebuild_index(self):
        self._reset_index()
        self._check_nodes(self._data["node"])
        self._index_rows(0)

    # define each property by hand, for speed
    @property
    def node(self):
        return self._column("node")

    @property
    def chromosome(self):
        return self._column("chromosome")

    @property
    def position(self):
        return self._column("position")

    @property
    def time(self) -> npt.NDArray[np.float64]:
        return self._column("time")

    @property
    def flags(self) -> npt.NDArray[np.uint32]:
        return self._column("flags")

    @property
    def derived_state(self):
        idx = self._extra_data_cols["derived_state"]
        return [row[idx] for row in self._extra_data]

    def add_row(self, node, position, derived_state, *, chromosome=0, time=None, flags=None, metadata=None) -> int:
        """
        Add a mutation to the table.

        :param int node: The ID of the node above which the mutation occurs
        :param int position: The position of the mutation, in the coordinates of
            ``node`` for the given ``chromosome``
        :param str derived_state: The allele produced by the mutation, which replaces
            the base at ``position``. This is usually a single character, but can be
            any string, e.g. to represent a small indel (see :ref:`sec_design_mutations`)
        :param int chromosome: The chromosome in ``node``'s genome (default: 0)
        :param float time: The time of the mutation. If ``None`` (default), the time is
            :data:`~giglib.UNKNOWN_TIME`.
        :param int flags: The flags for this mutation (default: ``None``, treated as 0).
            With :data:`~giglib.MUTATION_IS_MARK`, the row is a *mark*, which changes no
            base, and whose ``derived_state`` must be empty (see
            :ref:`sec_design_mutations_marks`)
        :param metadata: Any metadata for the mutation
        :return: The ID of the newly added mutation
        :rtype: int
        """
        self._check_not_frozen()
        if not isinstance(derived_state, str):
            raise TypeError(f"derived_state must be a string, not {derived_state!r}")
        if flags is None:
            flags = 0
        self._check_mark(flags, derived_state)
        node = int(node)
        if node < 0:
            raise ValueError(f"Mutation node IDs must be non-negative, not {node}")
        if chromosome < 0:  # checked before the row is stored, unlike in the index
            _RowRanges._check_chromosomes((chromosome,))
        if time is None:
            time = Const.UNKNOWN_TIME
        num_rows = len(self._data)
        if len(self._datastore) == num_rows:
            self._expand_datastore()
        self._datastore[num_rows] = (node, position, chromosome, time, flags)
        self._extra_data.append([derived_state, metadata])
        self._data = self._datastore[0 : num_rows + 1]
        self._index_row(node, int(chromosome), position, num_rows)
        return num_rows

    def append(self, obj) -> int:
        return self.add_row(**{k: v for k, v in self.to_dict(obj).items() if k in self._RowClass._fields})

    def clear(self):
        super().clear()
        self._reset_index()
        self._reset_flags()

    def copy(self):
        copy = super().copy()
        copy._rebuild_index()
        copy._flags, copy._num_validated = self._flags, self._num_validated
        copy._nodes_version, copy._iedges_seen = self._nodes_version, self._iedges_seen
        return copy

    def __eq__(self, other):
        # Unknown times are NaNs, so must be compared specially
        if len(self) != len(other):
            return False
        for name in self._data.dtype.names:
            if not np.array_equal(self._data[name], other._data[name], equal_nan=(name == "time")):
                return False
        return self._extra_data == other._extra_data

    def _reorder(self, order):
        """
        Reorder the rows of the table using an array of row indexes
        """
        self._subset(order)

    def _subset(self, ids):
        """
        Replace the rows of the table with the rows with the given IDs, in that order,
        which must keep the order of the mutations in each stack (at the same node,
        chromosome and position), e.g. by sorting stably, or by removing some rows. The
        flags that held for the whole table still hold (with the same node times).
        """
        self._check_not_frozen()
        flags = self.validity_flags
        ids = np.asarray(ids, dtype=np.int64)
        self._datastore[0 : len(ids)] = self._data[ids]  # indexing makes a copy
        self._data = self._datastore[0 : len(ids)]
        self._extra_data = [self._extra_data[i] for i in ids]
        self._rebuild_index()
        self._flags, self._num_validated = flags, len(ids)

    def ids_for_node(self, u, *, chromosome=None):
        """
        Return the IDs of the mutations above node ``u``, ordered by chromosome then
        position (and then by the order in which they occurred).

        :param int u: The node ID
        :param int chromosome: If not ``None``, only return mutations on this chromosome
        :return: A numpy array of mutation IDs
        :raises ValueError: If the mutations for a node are not adjacent in the table,
            or are not ordered by chromosome then position (use :meth:`~giglib.Tables.sort`)
        """
        return np.arange(*self._range_for_node(u, chromosome))

    def _range_for_node(self, u, chromosome=None):
        """
        Return the (start, end) range of IDs of the mutations above node ``u`` (on the
        given chromosome, if not ``None``), without creating an array of IDs. The range
        is (0, 0) if there are no such mutations.
        """
        if not self._node_ranges_valid:
            raise ValueError(
                "Mutations for the same node must be adjacent in the table, and ordered by "
                "chromosome, then position: call tables.sort() first"
            )
        if chromosome is None:
            return self._node_rows.span(u)
        return self._node_rows.range(u, chromosome)

    def _chromosomes_for_node(self, u):
        """
        Return the chromosome IDs of the mutations above node ``u``, as a tuple in
        ascending order
        """
        start, end = self._range_for_node(u)
        return tuple(np.unique(self._data["chromosome"][start:end]).tolist())

    def _max_pos_for_node(self, u, *, chromosome=None):
        """
        Return one more than the highest position of the mutations above node ``u``, on
        the given chromosome (or on any chromosome, if ``None``), or None if there are no
        such mutations. Like the maximum position of an iedge, this is an exclusive bound.
        """
        start, end = self._range_for_node(u, chromosome)
        if start == end:
            return None
        return int(self._data["position"][start:end].max()) + 1


TableClasses = collections.namedtuple("TableClasses", "nodes iedges individuals mutations provenances")


class _Shifts:
    """
    The conditions tested by a search of :meth:`Tables.find_homology_block` that found
    nothing, to work out where else it would find nothing (with ``return_empty_stretch=True``).

    **Invariant:** :meth:`range` gives the largest range of shifts ``j`` (integers, including
    0) in which every recorded condition is as it was at shift 0. Moving the position of
    ``u`` and the guess together by any shift in that range, the search makes the same
    choices, so finds nothing too. That holds only if *every* test that can change what the
    search does is recorded: so a new branch in the search must record its condition here,
    or the stretch given can include a position where a block would be found.

    Each position that the search uses is recorded as its ``value`` at shift 0 and a
    ``coefficient``: 1 or -1 for a position that moves with the start (in the same or the
    opposite direction), or 0 for one that doesn't, so that it is ``value + coefficient * j``
    at shift ``j``. Every condition is then linear in ``j``, so the range is found by
    intersecting the shifts in which each holds as it did, only when it is needed.
    """

    def __init__(self):
        self._lineages = []  # (value, coefficient, steps)
        self._intervals = []  # (value, coefficient, left, right)
        self._equalities = []  # (value, coefficient, other value, other coefficient)

    def lineage(self, value, coefficient, steps):
        """A position whose lineage (``steps``) must stay the same"""
        self._lineages.append((value, coefficient, steps))

    def interval(self, value, coefficient, left, right):
        """A position that must stay inside ``[left, right)``, or outside it, as it is now"""
        self._intervals.append((value, coefficient, left, right))

    def equal(self, value, coefficient, others):
        """
        A position compared with each of ``others`` (a dict of values to coefficients),
        which it must stay equal to, or different from, as it is now
        """
        for other_value, other_coefficient in others.items():
            self._equalities.append((value, coefficient, other_value, other_coefficient))

    def range(self, tables):
        """
        The range of shifts ``(lo, hi)`` (inclusive, either of which may be infinite) in
        which every condition is as it is at shift 0
        """
        lo, hi = -math.inf, math.inf
        conditions = list(self._intervals)
        for value, coefficient, steps in self._lineages:
            conditions.append((value, coefficient, *tables._lineage_extent(steps)))
        for value, coefficient, left, right in conditions:
            if coefficient == 0:
                continue
            # The shifts at which value + coefficient * j is in [left, right), as a range of j
            if coefficient > 0:
                inside = (left - value, right - 1 - value)
            else:
                inside = (value - right + 1, value - left)
            if left <= value < right:
                lo, hi = max(lo, inside[0]), min(hi, inside[1])
            elif inside[1] < 0:  # the shifts inside are all negative: stay above them
                lo = max(lo, inside[1] + 1)
            else:  # stay below them
                hi = min(hi, inside[0] - 1)
        for value, coefficient, other_value, other_coefficient in self._equalities:
            difference = coefficient - other_coefficient
            if difference == 0:
                continue  # as equal, or as different, at every shift
            if value == other_value:
                return 0, 0  # equal only at shift 0
            if (other_value - value) % difference != 0:
                continue  # never equal
            j = (other_value - value) // difference  # the shift at which they are equal
            if j > 0:
                hi = min(hi, j - 1)
            else:
                lo = max(lo, j + 1)
        return lo, hi


class Tables:
    """
    A group of tables which can describe a Genetic Inheritance Graph (GIG). This
    class is intentionally similar to a *tskit* :class:`~tskit:tskit.TableCollection`.
    """

    _frozen = False

    table_classes = TableClasses(NodeTable, IEdgeTable, IndividualTable, MutationTable, ProvenanceTable)

    def __init__(
        self,
        time_units=None,
        *,
        initial_sizes=None,
    ):
        """
        :param str time_units: The units of time used, e.g. "generations" or "years"
        :param dict initial_sizes: A dictionary of the initial number of rows
            expected for each table,
            e.g. ``{"nodes": 1000, "iedges": 1000, "mutations": 1000}``. Missing
            keys will be set to the default ``initial_size`` for that type of table.
        """
        if initial_sizes is None:
            initial_sizes = {}
        for name, cls in zip(self.table_classes._fields, self.table_classes):
            setattr(self, name, cls(initial_size=initial_sizes.get(name, None)))
        self.time_units = "unknown" if time_units is None else time_units
        #: A dict mapping alleles to their complements, used when decoding alleles
        #: that are inherited through an inversion (see
        #: :ref:`sec_design_mutations_strands`). Defaults to the IUPAC nucleotide
        #: codes plus ``"-"``. Set to ``{}`` to turn complementing off.
        self.allele_complements = dict(DEFAULT_ALLELE_COMPLEMENTS)
        #: Metadata for the tables as a whole (as _tskit_'s top-level metadata), e.g. a
        #: simulator's parameters: any Python object, like the metadata of a row, or
        #: ``None`` (the default). A program that writes it should keep its entries under
        #: a key of its own (as SLiM does, under ``"SLiM"``), so that it can coexist with
        #: other programs' metadata. Frozen tables can't have their metadata replaced, but
        #: its contents shouldn't be changed in place either. It must be copyable with
        #: :func:`copy.deepcopy`, and comparable with ``==``, and to be written to a tree
        #: sequence, it must be bytes, or writable as JSON (see
        #: :meth:`~giglib.Graph.to_tree_sequence`).
        self.metadata = None

    def __eq__(self, other) -> bool:
        return self.equals(other)

    def equals(self, other, *, ignore_provenance=False, ignore_timestamps=False) -> bool:
        """
        Return True if these tables are equal to ``other``: as ``==``, but optionally
        ignoring provenance, e.g. to compare the results of two runs, whose records differ
        at least in their timestamps.

        :param Tables other: The tables to compare with
        :param bool ignore_provenance: If True, ignore the provenance tables (default: False)
        :param bool ignore_timestamps: If True, compare the provenance records but not their
            timestamps (default: False)
        :rtype: bool
        """
        for name in self.table_classes._fields:
            if name == "provenances":
                continue
            if getattr(self, name) != getattr(other, name):
                return False
        if not ignore_provenance:
            records, other_records = self.provenances._extra_data, other.provenances._extra_data
            if ignore_timestamps:
                records = [record for _, record in records]
                other_records = [record for _, record in other_records]
            if records != other_records:
                return False
        if self.time_units != other.time_units:
            return False
        if dict(self.allele_complements) != dict(other.allele_complements):
            return False
        if self.metadata != other.metadata:
            return False
        return True

    def _repr_html_(self):
        """
        Called e.g. by jupyter notebooks to render tables
        """
        html = ""
        for name in self.table_classes._fields:
            html += f"<h3>{name}</h3>"
            html += getattr(self, name)._repr_html_()
        return html

    def freeze(self):
        """
        Freeze all tables so they cannot be modified
        """
        for name in self.table_classes._fields:
            getattr(self, name).freeze()
        self.allele_complements = types.MappingProxyType(dict(self.allele_complements))
        self._frozen = True

    def _check_not_frozen(self):
        if self._frozen:
            raise ValueError(FROZEN_MESSAGE)

    def __setattr__(self, attr, value):
        self._check_not_frozen()
        return super().__setattr__(attr, value)

    def clear(self):
        """
        Clear all tables
        """
        for name in self.table_classes._fields:
            getattr(self, name).clear()

    def copy(self):
        """
        Return an unfrozen deep copy of the tables.

        :return: A deep copy of the tables
        :rtype: giglib.Tables
        """
        copy = self.__class__()
        for name in self.table_classes._fields:
            setattr(copy, name, getattr(self, name).copy())
        # The copied node table has a new version, but has the same rows, so iedge flags
        # checked against this node table also hold for the copy
        if self.iedges._nodes_version == self.nodes._version:
            copy.iedges._nodes_version = copy.nodes._version
        # Likewise for the mutations, which were also checked against the iedges
        mutations = self.mutations
        if mutations._nodes_version == self.nodes._version:
            copy.mutations._nodes_version = copy.nodes._version
        if mutations._iedges_seen == (self.iedges._serial, len(self.iedges)):
            copy.mutations._iedges_seen = (copy.iedges._serial, len(copy.iedges))
        copy.time_units = self.time_units
        copy.allele_complements = dict(self.allele_complements)
        copy.metadata = deepcopy(self.metadata)
        return copy

    def dump(self, file):
        """
        Save these tables to a file, which :meth:`Tables.load` (or :func:`giglib.load`,
        for a GIG) loads (experimental: see :ref:`sec_usage_saving`). Every row of every
        table is saved, in order, with ``time_units``, :attr:`allele_complements` and
        :attr:`metadata`. The tables needn't be valid (e.g. to save a simulation as it
        goes). The indexes are not saved, but rebuilt when loading, and nor are the validity
        flags: :func:`giglib.load` validates the tables, but :meth:`Tables.load` doesn't.
        Metadata is saved as JSON, so it must be ``None``, or made of ``bool``,
        ``int``, ``float`` (finite), ``str``, ``list`` and ``dict`` (with ``str`` keys),
        which load unchanged. Anything else (e.g. a tuple, bytes, or a numpy number)
        raises an error, and no file is written. A file is written under a temporary name
        and then renamed, so if saving fails, an existing file is unchanged.

        Saving needs the optional ``zarr`` package (version 3 or later).

        :param file: The path of the file to write (a zip file, replaced if it exists, with
            the extension ``.gig`` by convention), or a ``zarr`` store (e.g. a
            ``zarr.storage.LocalStore``, for a directory)
        :raises ValueError: if any metadata can't be saved
        """
        fileformat.dump(self, file)

    @classmethod
    def load(cls, file):
        """
        Load tables saved by :meth:`Tables.dump` or :meth:`Graph.dump` (experimental: see
        :ref:`sec_usage_saving`). The indexes are rebuilt, but the tables are not
        validated: call :meth:`validate` (or :meth:`graph`) to check them, or use
        :func:`giglib.load` to load a GIG.

        :param file: The path of a file written by ``dump()``, or a ``zarr`` store
        :return: The tables
        :rtype: Tables
        :raises giglib.FileFormatError: if the file is not a giglib file, is malformed,
            or has a format version that this version of giglib can't load
        """
        return fileformat.load(file)

    def __str__(self):
        # To do: make this look nicer
        return "\n\n".join(
            [
                "== NODES ==\n" + str(self.nodes),
                "== I-EDGES ==\n" + str(self.iedges),
                "== MUTATIONS ==\n" + str(self.mutations),
            ]
        )

    def sort(self, shrink_memory=False):
        """
        Sort the tables in place. This affects the iedges and mutations tables.
        Iedges are grouped by child, in order of decreasing child time (then
        increasing child ID), and within each child are ordered by chromosome then
        left position. Mutations are grouped by node in the same way, and within each
        node are ordered by chromosome then position. The sort is stable, so mutations
        at the same node, chromosome and position keep their existing order (which
        defines the order in which they occurred).
        """
        self._check_not_frozen()
        self._sort_mutations()
        self._sort_iedges(shrink_memory=shrink_memory)

    def _sort_iedges(self, shrink_memory=False):
        # index to sort edges so they are sorted by child time
        # and grouped by child id. Within each group with the same child ID,
        # the edges are sorted by child_left
        iedges = self.iedges
        if len(iedges) == 0:
            return
        edge_order = np.lexsort(
            (
                iedges.child_left,
                iedges.child_chromosome,
                iedges.child,
                -self.nodes.time[iedges.child],  # Primary key
            )
        )
        if shrink_memory:
            iedges._datastore = iedges._data.copy()[edge_order]
            iedges._data = iedges._datastore[:]
        else:
            iedges._datastore[0 : len(iedges)] = iedges._data[edge_order]
        iedges._child_rows = _RowRanges()
        iedges._child_rows.add_block(iedges._data["child"], 0, iedges._data["child_chromosome"])

        # The sort order uses the current node times. Other node-time flags may be out
        # of date if the node table has changed, so they are removed.
        if iedges._nodes_version != self.nodes._version:
            iedges.unset_bitflag(ValidityFlags.IEDGES_COMBO_NODE_TABLE)
        iedges.set_bitflag(ValidityFlags.IEDGES_SORTED)
        iedges._nodes_version = self.nodes._version

    def _mutation_sort_order(self):
        """
        Return the (stable) order of mutations, grouped by node in order of decreasing
        node time then increasing node ID, then by chromosome, then by position
        """
        mutations = self.mutations
        node = mutations.node
        if len(node) > 0 and (node.min() < 0 or node.max() >= len(self.nodes)):
            raise ValueError("Mutations refer to nodes that are not in the node table")
        return np.lexsort((mutations.position, mutations.chromosome, node, -self.nodes.time[node]))

    def _sort_mutations(self):
        if len(self.mutations) > 0:
            self.mutations._reorder(self._mutation_sort_order())

    @property
    def edges(self):
        """
        Not part of the giglib API (emits a :class:`~giglib.TskitNameWarning`): use
        ``tables.iedges``
        """
        warn_tskit_name("edges", "tables.iedges", obj="tables", tskit_obj="tables")
        return self.iedges

    def graph(self):
        """
        Return a genetic inheritance graph (Graph) object based on these tables. This
        requires the tables to satisfy all the validity requirements of a GIG
        (:data:`~giglib.ValidityFlags.GIG`). In summary:

            * Iedges have non-negative integer node IDs, coordinates and chromosome IDs, and child and
              parent intervals of the same length, with ``child_left < child_right``.
            * Each position of a child's chromosome is covered by at most one iedge
              (even if the iedges share a parent), and every parent is older than
              its child.
            * Iedges with the same ``edge`` ID (if not ``NULL``) have the same child and
              parent.
            * The iedges are in the canonical order: grouped by child, with children
              ordered by time (oldest first) and then ID, and each child's iedges
              ordered by chromosome and then position. Calling :meth:`sort` first
              gives this order.

        The nodes are not required to be in any particular order (e.g. by time). The
        requirements, and their flags, are described in full in :ref:`sec_validation`.

        Requirements whose flags are already set are trusted (apart from those that
        depend on node times, which are always rechecked), and the others are checked
        (and their flags set) using :meth:`validate`.

        :return: A genetic inheritance graph object
        :rtype: giglib.Graph

        """
        from .graph import Graph

        return Graph(self)

    def validate(self, flags=None, *, recheck=False):
        """
        Check that the iedges satisfy the given validity requirements, and record each
        one that is satisfied by setting its flag (see :ref:`sec_validation`). An error
        is raised for the first requirement that is not satisfied.

        Validation is incremental: requirements that were already satisfied when the
        tables were last validated are only checked for the rows added since then, so
        validating after adding a few rows is cheap, however large the tables are. The
        exceptions are requirements that depend on node times, which are checked for
        all the rows if the node table has been changed (other than by adding rows)
        since they were checked. Flags set directly with
        :meth:`~tables.IEdgeTable.set_bitflag` are trusted in the same way, without
        being checked.

        :param int flags: The :class:`~giglib.ValidityFlags` to check, combined using ``|``
            (default: ``None``, meaning all the requirements of a GIG, i.e.
            :data:`~giglib.ValidityFlags.GIG`)
        :param bool recheck: If ``True``, check all the requirements in ``flags`` for
            all the rows, even if they have been checked before. This is mainly intended
            for testing. Default: ``False``.
        :raises ValueError: If a requirement is not satisfied
        """
        if flags is None:
            flags = ValidityFlags.GIG
        mutation_flags = ValidityFlags(flags & ValidityFlags.MUTATIONS_ALL)
        flags = ValidityFlags(flags & ValidityFlags.IEDGES_ALL)
        iedges = self.iedges
        num_rows = len(iedges)
        self._recheck_node_flags(flags)
        # The requirements known to hold for the validated rows (those before `start`)
        known, start = iedges._flags, iedges._num_validated
        if recheck:
            self._check_iedges(flags)
        else:
            self._check_iedges(flags & ~known)  # all rows
            self._check_iedges(flags & known, start=start)  # only the new rows
        # Requirements that were not checked only hold for the whole table if there
        # are no new rows
        new = (ValidityFlags(flags), num_rows, self.nodes._version)
        if start == num_rows:
            new = (new[0] | known, *new[1:])
        current = (iedges._flags, iedges._num_validated, iedges._nodes_version)
        if current != new and not (self._frozen and current[:2] == new[:2]):
            # (for frozen tables, only the node table version can differ, which needn't be
            # recorded: their node table can't change)
            iedges._flags, iedges._num_validated, iedges._nodes_version = new  # (fails if frozen)
        if mutation_flags:
            self._validate_mutations(mutation_flags, recheck=recheck)

    def _current_mutation_flags(self):
        """
        The mutation flags (other than those of their order, which are always up to date)
        that hold for the whole table, and are still current: those that depend on the
        node times or the iedges are only current if these haven't changed since they were
        checked
        """
        mutations = self.mutations
        flags = mutations.validity_flags & ~ValidityFlags.MUTATIONS_WITHIN_NODE_SORTED
        if mutations._nodes_version != self.nodes._version:
            flags &= ~ValidityFlags.MUTATIONS_COMBO_NODE_TABLE
        if mutations._iedges_seen != (self.iedges._serial, len(self.iedges)):
            flags &= ~ValidityFlags.MUTATIONS_PARENT_TIMES
        return flags

    def _validate_mutations(self, flags, *, recheck=False):
        """
        The mutations part of :meth:`validate`: as for the iedges, incremental, except that
        the flags that depend on the node times, or on the iedges (a mutation can be given a
        younger parent by adding iedges), are checked for all the rows if these have changed
        since they were checked
        """
        mutations = self.mutations
        # Their order is recorded by the index as rows are added, so only needs checking
        self._check_mutations(flags & ValidityFlags.MUTATIONS_WITHIN_NODE_SORTED)
        flags &= ~ValidityFlags.MUTATIONS_WITHIN_NODE_SORTED
        num_rows = len(mutations)
        start = mutations._num_validated
        known = mutations._flags & ~ValidityFlags.MUTATIONS_WITHIN_NODE_SORTED
        if mutations._nodes_version != self.nodes._version:
            known &= ~ValidityFlags.MUTATIONS_COMBO_NODE_TABLE
        if mutations._iedges_seen != (self.iedges._serial, len(self.iedges)):
            known &= ~ValidityFlags.MUTATIONS_PARENT_TIMES
        if recheck:
            self._check_mutations(flags)
        else:
            self._check_mutations(flags & ~known)  # all rows
            self._check_mutations(flags & known, start=start)  # only the new rows
        if self._frozen:
            return  # (the checks are all that's needed: frozen tables can't change)
        new_flags = flags | known if start == num_rows else flags
        mutations._flags, mutations._num_validated = ValidityFlags(new_flags), num_rows
        mutations._nodes_version = self.nodes._version
        mutations._iedges_seen = (self.iedges._serial, len(self.iedges))

    def _keep_mutation_flags(self, flags):
        """
        Set the given mutation flags (e.g. those kept by a table algorithm) for the whole
        table, as checked against the current node table and iedges
        """
        mutations = self.mutations
        mutations._flags, mutations._num_validated = ValidityFlags(flags), len(mutations)
        mutations._nodes_version = self.nodes._version
        mutations._iedges_seen = (self.iedges._serial, len(self.iedges))

    def _check_mutations(self, flags, start=0, stop=None):
        """
        Raise a ValueError if the rows of the mutations table from ``start`` onwards (up to,
        but not including, ``stop``, if given) do not satisfy each of the requirements in
        ``flags``, given that the earlier rows do. This is the only implementation of the
        validity rules for mutations. Checks are made on whole columns.
        """
        mutations = self.mutations
        if flags & ValidityFlags.MUTATIONS_WITHIN_NODE_SORTED and not mutations._node_ranges_valid:
            raise ValueError(
                "Mutations are not in the required order (grouped by node, then by chromosome and "
                "position): call tables.sort() first"
            )
        stop = len(mutations) if stop is None else stop
        if start >= stop or not flags & ~ValidityFlags.MUTATIONS_WITHIN_NODE_SORTED:
            return
        node, position, time = mutations.node[start:stop], mutations.position[start:stop], mutations.time[start:stop]
        known = ~is_unknown_time(time)
        node_time = self.nodes.time
        if flags & ValidityFlags.MUTATIONS_POSITIONS:
            if np.any(position < 0):
                raise ValueError(f"Mutations {start + np.flatnonzero(position < 0)} have negative positions")
            chromosome = mutations.chromosome[start:stop]
            if np.any(chromosome < 0):
                raise ValueError(f"Mutations {start + np.flatnonzero(chromosome < 0)} have negative chromosome IDs")
        if flags & ValidityFlags.MUTATIONS_NODE_TIMES:
            missing = (node < 0) | (node >= len(self.nodes))
            if np.any(missing):
                raise ValueError(
                    f"Mutations {start + np.flatnonzero(missing)} refer to nodes that are not in the node table"
                )
            if not np.all(np.isfinite(time[known])):
                bad = start + np.flatnonzero(known & ~np.isfinite(time))
                raise ValueError(f"Mutations {bad} have times that are neither finite nor UNKNOWN_TIME")
            too_young = known & (time < node_time[node])
            if np.any(too_young):
                i = np.argmax(too_young)
                raise ValueError(
                    f"Mutation {start + i} has time {time[i]}, younger than its node ({node_time[node[i]]})"
                )
        if flags & ValidityFlags.MUTATIONS_TIME_ORDERED:
            self._check_mutation_time_order(start, stop)
        if flags & ValidityFlags.MUTATIONS_PARENT_TIMES:
            self._check_mutation_parent_times(start, stop)

    def _check_mutation_time_order(self, start, stop):
        """
        Check that, in each stack (mutations at the same node, chromosome and position),
        known times are oldest first, for the stacks of the rows from ``start`` to ``stop``
        """
        mutations = self.mutations
        if mutations._node_ranges_valid:
            # Each stack is a run of rows: include the rows of the first one before start
            first = (mutations.node[start], mutations.chromosome[start], mutations.position[start])
            while (
                start > 0
                and (
                    mutations.node[start - 1],
                    mutations.chromosome[start - 1],
                    mutations.position[start - 1],
                )
                == first
            ):
                start -= 1
            ids = np.arange(start, stop)
        else:
            # Gather the rows of the stacks of the new rows (all the rows of their nodes),
            # keeping their order in the table: a new row can only break its own stack
            ids = np.flatnonzero(np.isin(mutations.node, mutations.node[start:stop]))
            ids = ids[np.lexsort((ids, mutations.position[ids], mutations.chromosome[ids], mutations.node[ids]))]
        ids = ids[~is_unknown_time(mutations.time[ids])]
        node, chromosome = mutations.node[ids], mutations.chromosome[ids]
        position, time = mutations.position[ids], mutations.time[ids]
        same_stack = (node[1:] == node[:-1]) & (chromosome[1:] == chromosome[:-1]) & (position[1:] == position[:-1])
        out_of_order = same_stack & (time[1:] > time[:-1])
        if np.any(out_of_order):
            i = ids[1 + np.argmax(out_of_order)]
            raise ValueError(
                f"Mutation {i} has time {mutations.time[i]}, older than a previous mutation at the same "
                "node and position: mutations at the same position must be in time order"
            )

    def _check_mutation_parent_times(self, start, stop):
        """
        Check that each mutation from ``start`` to ``stop`` with a known time is younger
        than the parent of its node at its position, if any. The iedges above the mutations
        in each run on the same chromosome of a node are found together, by bisection of the
        node's iedges, so this needs those to be sorted and non-overlapping.
        """
        self._require_iedge_flags(
            ValidityFlags.IEDGES_FOR_TRACING
            | ValidityFlags.IEDGES_WITHIN_CHILD_SORTED
            | ValidityFlags.IEDGES_FOR_CHILD_NONOVERLAPPING,
            "Checking the times of mutations against their parents",
            validated_rows=True,
        )
        mutations, iedges, node_time = self.mutations, self.iedges, self.nodes.time
        ids = start + np.flatnonzero(~is_unknown_time(mutations.time[start:stop]))
        if len(ids) == 0:
            return
        node, chromosome = mutations.node[ids], mutations.chromosome[ids]
        position, time = mutations.position[ids], mutations.time[ids]
        same_node = (node[1:] == node[:-1]) & (chromosome[1:] == chromosome[:-1])
        run_starts = np.flatnonzero(np.concatenate(([True], ~same_node))).tolist()
        for first, end in zip(run_starts, [*run_starts[1:], len(ids)]):
            above = iedges.ids_for_child(int(node[first]), chromosome=int(chromosome[first]))
            if len(above) == 0:
                continue
            positions = position[first:end]
            j = np.searchsorted(iedges.child_left[above], positions, side="right") - 1
            covered = (j >= 0) & (positions < iedges.child_right[above[np.maximum(j, 0)]])
            parent_time = node_time[iedges.parent[above[j[covered]]]]
            too_old = time[first:end][covered] >= parent_time
            if np.any(too_old):
                k = np.argmax(too_old)
                i = ids[first + np.flatnonzero(covered)[k]]
                raise ValueError(
                    f"Mutation {i} has time {mutations.time[i]}, which is not younger than the parent "
                    f"of node {mutations.node[i]} at that position (time {parent_time[k]})"
                )

    def _recheck_node_flags(self, flags):
        """
        If the node table has changed (other than by adding rows) since the iedge
        requirements that depend on node times were checked, check those in ``flags``
        again for the validated rows, raising a ValueError if they no longer hold. The
        others that depend on node times are removed.
        """
        iedges = self.iedges
        if iedges._nodes_version == self.nodes._version:
            return
        node_flags = ValidityFlags.IEDGES_COMBO_NODE_TABLE
        recheck = flags & iedges._flags & node_flags
        self._check_iedges(recheck, stop=iedges._num_validated)
        if self._frozen:
            return  # (the node table of frozen tables can't change, so no need to record this)
        iedges._flags &= ~(node_flags & ~recheck)
        iedges._nodes_version = self.nodes._version

    def _keep_iedge_flags(self, flags):
        """
        Set the given iedge flags (e.g. those kept by a table algorithm), which must
        already have been checked against the current node table
        """
        self.iedges.set_bitflag(flags)
        self.iedges._nodes_version = self.nodes._version

    def _order_independent_flags(self):
        """
        Return the order-independent iedge flags of these tables, for keeping on iedges
        that are rebuilt from the current ones (e.g. by trimming them, or removing some,
        with node times unchanged). Those that depend on node times are rechecked first
        if the node table has changed, raising an error if they no longer hold.
        """
        flags = self.iedges.validity_flags & ValidityFlags.IEDGES_ORDER_INDEPENDENT
        self._recheck_node_flags(flags)
        return flags

    def _require_iedge_flags(self, flags, method, *, validated_rows=False):
        """
        Raise a ValueError naming the missing flags, if the iedges table does not have
        all of the given validity flags. If ``validated_rows`` is True, it is enough for
        them to hold for the validated rows (in which case the method must only read
        those rows, e.g. by using :meth:`IEdgeTable.ids_for_child`). Flags that depend on
        node times are rechecked first if the node table has changed since they were
        checked.
        """
        self._recheck_node_flags(flags)
        have = self.iedges._flags if validated_rows else self.iedges.validity_flags
        missing = ValidityFlags(flags & ~have)
        if missing:
            names = ", ".join(flag.name for flag in ValidityFlags if flag in missing and flag.bit_count() == 1)
            raise ValueError(
                f"{method} requires the iedges to have these validity flags, which are not set: {names}. "
                "Use tables.validate() to check and set them (see the Validation page of the docs)."
            )

    def _check_iedges(self, flags, start=0, stop=None):
        """
        Raise a ValueError if the rows of the iedges table from ``start`` onwards (up to,
        but not including, ``stop``, if given) do not satisfy each of the requirements in
        ``flags``, given that the earlier rows do.
        This is the only implementation of the validity rules. Checks are made on whole
        columns, in an order that reports the most fundamental problem first.

        Most rules only involve each row, or each row and the previous one, so only the
        new rows (and the one before them) are read. The exceptions are
        :data:`~giglib.ValidityFlags.IEDGES_FOR_CHILD_ADJACENT` and
        :data:`~giglib.ValidityFlags.IEDGES_FOR_CHILD_NONOVERLAPPING`, which use the index
        of rows for each child, and :data:`~giglib.ValidityFlags.IEDGES_SAME_CHILD_PARENT_FOR_EDGE`,
        which looks at any earlier rows with the same edge IDs as the new ones.
        """
        iedges = self.iedges
        stop = len(iedges) if stop is None else stop
        if flags == 0 or start >= stop:
            return
        flags = int(flags)  # (testing bits of an int is much faster than of a ValidityFlags)
        # Rules that compare each row with the previous one also need the row before
        # `start`. Columns are read from `prev`, and new rows start at index `first`.
        prev = max(start - 1, 0)
        first = start - prev

        def column(name):
            return getattr(iedges, name)[prev:stop]

        child, parent = column("child"), column("parent")
        child_left, child_right = column("child_left"), column("child_right")
        parent_left, parent_right = column("parent_left"), column("parent_right")
        child_chromosome = column("child_chromosome")
        needs_times = _BITS.IEDGES_COMBO_NODE_TABLE

        def fail_if(bad, message, row_offset=start):
            # `bad` is a boolean array, whose first element refers to row `row_offset`
            if bad.any():
                bad = np.flatnonzero(bad) + row_offset
                raise ValueError(message.format(first=int(bad[0]), all=bad))

        def first_row_of(u):
            # The first row of child u, from the index of rows for each child
            return iedges._child_rows.span(u)[0]

        # Per-row rules: check the new rows only
        if flags & needs_times:
            # Node IDs must refer to nodes (guaranteed by IEDGES_PARENT_OLDER_THAN_CHILD)
            for name, nodes in (("child", child[first:]), ("parent", parent[first:])):
                fail_if(nodes < 0, f"Iedge {{first}} contains negative {name} ID")
                fail_if(nodes >= len(self.nodes), f"Iedge {{first}} contains {name} ID >= num nodes")
        if flags & _BITS.IEDGES_INTEGERS:
            # Values are always integers (add_row refuses others), so only
            # non-negativity needs checking. The edge ID may be negative (NULL).
            for name, values in (
                ("child_left", child_left),
                ("child_right", child_right),
                ("parent_left", parent_left),
                ("parent_right", parent_right),
                ("child_chromosome", column("child_chromosome")),
                ("parent_chromosome", column("parent_chromosome")),
            ):
                fail_if(values[first:] < 0, f"Iedge {{first}} has a negative {name}")
        times = self.nodes.time
        if flags & _BITS.IEDGES_PARENT_OLDER_THAN_CHILD:
            # (written so that NaN times, and so self-edges with NaN times, also fail)
            bad = np.flatnonzero(~(times[parent[first:]] > times[child[first:]]))
            if len(bad) > 0:
                i = int(bad[0]) + start
                raise ValueError(f"Edge {i}: parent node {iedges.parent[i]} not older than child {iedges.child[i]}")
        if flags & _BITS.IEDGES_INTERVALS:

            def span(a, b):
                # The length of an interval, which can be up to 2**64 - 1 if the ends are
                # not checked to be non-negative: the int64 difference may wrap around,
                # but is then correct as a uint64
                return (np.maximum(a, b) - np.minimum(a, b)).astype(np.uint64)

            fail_if(
                span(parent_left[first:], parent_right[first:]) != span(child_left[first:], child_right[first:]),
                "iedges {all} have different child and parent spans",
            )
        if flags & _BITS.IEDGES_CHILD_INTERVAL_POSITIVE:
            fail_if(child_left[first:] >= child_right[first:], "child_left >= child_right for iedges {all}")
        if flags & _BITS.IEDGES_SAME_CHILD_PARENT_FOR_EDGE:
            edge = iedges.edge[:stop]
            new_ids = np.unique(edge[start:])
            new_ids = new_ids[new_ids != NULL]
            if len(new_ids) > 0:
                rows = np.isin(edge, new_ids)  # including any earlier rows with these IDs
                combos = np.unique(
                    np.column_stack((edge[rows], iedges.child[:stop][rows], iedges.parent[:stop][rows])), axis=0
                )
                if len(combos) != len(new_ids):
                    raise ValueError("iedges with the same edge ID have different child-parent combinations")

        # Ordering rules: compare each row with the previous one (row_offset=prev + 1).
        # Values are compared directly, as differences could overflow.
        same_child = child[1:] == child[:-1]
        same_chromosome = same_child & (child_chromosome[1:] == child_chromosome[:-1])
        if flags & (_BITS.IEDGES_PRIMARY_ORDER_CHILD_TIME_DESC | _BITS.IEDGES_SECONDARY_ORDER_CHILD_ID_ASC):
            child_time = times[child]
        if flags & _BITS.IEDGES_PRIMARY_ORDER_CHILD_TIME_DESC:
            fail_if(child_time[1:] > child_time[:-1], "iedges are not sorted by child time, descending", prev + 1)
        if flags & _BITS.IEDGES_SECONDARY_ORDER_CHILD_ID_ASC:
            fail_if(
                (child_time[1:] == child_time[:-1]) & (child[1:] < child[:-1]),
                "iedges are not sorted by child time (desc) then ID (asc)",
                prev + 1,
            )
        if flags & _BITS.IEDGES_FOR_CHILD_ADJACENT:
            message = "iedges for each child are not adjacent"
            if np.count_nonzero(~same_child) + 1 != len(np.unique(child)):
                raise ValueError(message)
            if start > 0:
                # The children of the new rows (other than that of the row before them)
                # must not have earlier rows
                for u in set(np.unique(child[first:]).tolist()) - {int(child[0])}:
                    if first_row_of(u) < start:
                        raise ValueError(message)
        if flags & _BITS.IEDGES_FOR_CHILD_PRIMARY_ORDER_CHR_ASC:
            fail_if(
                same_child & (child_chromosome[1:] < child_chromosome[:-1]),
                "iedges for a given child are not sorted by chromosome",
                prev + 1,
            )
        if flags & _BITS.IEDGES_FOR_CHILD_SECONDARY_ORDER_LEFT_ASC:
            fail_if(
                same_chromosome & (child_left[1:] <= child_left[:-1]),
                "iedges for a given child/chr are not sorted by left pos",
                prev + 1,
            )
        sorted_within_child = _BITS.IEDGES_WITHIN_CHILD_SORTED | _BITS.IEDGES_CHILD_INTERVAL_POSITIVE
        if flags & _BITS.IEDGES_FOR_CHILD_NONOVERLAPPING and (flags & sorted_within_child) == sorted_within_child:
            # The iedges of each child are (just checked to be) sorted by position, with
            # positive spans, so (given that the earlier rows don't overlap) they don't
            # overlap if each starts at or after the end of the previous one
            bad = np.flatnonzero(same_chromosome & (child_left[1:] < child_right[:-1]))
            if len(bad) > 0:
                i = prev + 1 + int(bad[0])
                raise ValueError(
                    f"Node {iedges.child[i]} has multiple or duplicate parents at position {iedges.child_left[i]}"
                )
        elif flags & _BITS.IEDGES_FOR_CHILD_NONOVERLAPPING:
            # Check all the rows of the children of the new rows
            if start == 0:
                rows = np.arange(stop)
            elif flags & _BITS.IEDGES_FOR_CHILD_ADJACENT:
                # (just checked) the rows of each child are adjacent
                rows = np.arange(first_row_of(int(child[0])), stop)
            else:
                rows = np.flatnonzero(np.isin(iedges.child[:stop], child[first:]))
            r_child, r_chromosome = iedges.child[rows], iedges.child_chromosome[rows]
            r_left, r_right = iedges.child_left[rows], iedges.child_right[rows]
            # Sort by child, chromosome and left position, so this works whatever the
            # order of the iedges
            order = np.lexsort((r_left, r_chromosome, r_child))
            same = (np.diff(r_child[order]) == 0) & (np.diff(r_chromosome[order]) == 0)
            overlap = same & (r_left[order][1:] < r_right[order][:-1])
            bad = np.flatnonzero(overlap)
            if len(bad) > 0:
                i = rows[order[bad[0] + 1]]
                raise ValueError(
                    f"Node {iedges.child[i]} has multiple or duplicate parents at position {iedges.child_left[i]}"
                )

    def filter_nodes(self, flags=None, time=None):
        """
        Return the IDs of nodes matching the given criteria. Like other ``Tables``
        accessors, this returns IDs: to get :class:`~giglib.graph.Node` objects
        instead, use :meth:`Graph.filter_nodes`. See :meth:`~giglib.tables.NodeTable.filter`
        for the meaning of the parameters.

        :rtype: numpy.ndarray
        """
        return self.nodes.filter(flags=flags, time=time)

    def sample_nodes(self, time=None):
        """
        Return the IDs of sample nodes. This is an alias for
        ``filter_nodes(flags=giglib.NODE_IS_SAMPLE, time=time)``.

        :rtype: numpy.ndarray
        """
        return self.filter_nodes(flags=NODE_IS_SAMPLE, time=time)

    def change_times(self, timedelta):
        """
        Add a value to all times (nodes and mutations)
        """
        self._check_not_frozen()
        self.nodes._data["time"] += timedelta
        self.nodes._changed()
        known = ~is_unknown_time(self.mutations.time)
        self.mutations._data["time"][known] += timedelta

    def decapitate(self, time, *, discard_old_mutations=False):
        """
        Remove nodes that are older than a certain time, and edges that have those
        as parents. Also remove individuals associated with those nodes.

        Mutations above removed nodes, and mutations whose (known) time is at least
        ``time``, are removed. Since a GIG has no per-site ancestral states (see
        :ref:`sec_design_mutations`), information about alleles would then be lost.
        So by default, wherever a remaining node loses its parent or its own old
        mutations, mutations with unknown time are added above that node, recording the
        alleles it inherited from above at those positions (and any mutations at that
        node and position that came before the removed ones are also removed). This
        means that the haplotypes of all remaining nodes are unchanged by decapitation.

        :param float time: The time at or before which nodes should be removed
        :param bool discard_old_mutations: If False (default), the alleles produced by
            mutations at least as old as ``time`` are recorded by new mutations above
            the nodes that lose their parents, as described above, so that haplotypes
            are unchanged. If True, these old mutations are simply discarded, as in
            :meth:`tskit:tskit.TreeSequence.decapitate`.

            .. warning::
                With ``discard_old_mutations=True``, ancestral states (which are given
                by mutations above roots) are removed along with the roots, so
                positions whose alleles were only defined by older mutations become
                missing data, and haplotypes may change.

        :return: An array mapping old node ids to new node ids (or -1 if removed)
        :rtype: numpy.ndarray

        """
        replacements, superseded = {}, []
        if not discard_old_mutations and len(self.mutations) > 0:
            replacements, superseded = self._alleles_inherited_across(time)
        # The kept iedges are copies of old ones, between nodes whose times are unchanged,
        # so keep the guarantees that don't depend on the order of the iedges (sorting
        # gives those that do)
        kept_flags = self._order_independent_flags()
        individuals = IndividualTable()
        individual_map = {NULL: NULL}
        nodes = NodeTable()
        node_map = np.full(len(self.nodes), NULL, dtype=np.int64)
        iedges = IEdgeTable()
        for u, nd in enumerate(self.nodes):
            if nd.time < time:
                i = nd.individual
                if i not in individual_map:  # NB: NULL (no individual) is already mapped
                    parents = self.individuals[i].parents
                    individual_map[i] = individuals.add_row(parents=tuple(individual_map.get(j, NULL) for j in parents))
                node_map[u] = nodes.add_row(time=nd.time, flags=nd.flags, individual=individual_map[i])
        for ie in self.iedges:
            if node_map[ie.parent] != NULL and node_map[ie.child] != NULL:
                iedges.add_row(
                    node_map[ie.child],
                    node_map[ie.parent],
                    child_left=ie.child_left,
                    child_right=ie.child_right,
                    parent_left=ie.parent_left,
                    parent_right=ie.parent_right,
                    child_chromosome=ie.child_chromosome,
                    parent_chromosome=ie.parent_chromosome,
                )
        self.nodes = nodes
        self.iedges = iedges
        self.individuals = individuals

        old_mutations = self.mutations
        mutations = MutationTable()
        # Replacements come first, so that they precede (i.e. are older than) any
        # retained mutations at the same node and position after the (stable) sort
        for (u, chromosome, position), allele in sorted(replacements.items()):
            mutations.add_row(node_map[u], position, allele, chromosome=chromosome)
        keep = (node_map[old_mutations.node] != NULL) & ~(old_mutations.time >= time)  # unknown times are NaN
        keep[superseded] = False
        for i in np.flatnonzero(keep):
            m = old_mutations[i]
            mutations.add_row(
                node_map[m.node],
                m.position,
                m.derived_state,
                chromosome=m.chromosome,
                time=None if is_unknown_time(m.time) else m.time,
                flags=m.flags,
                metadata=m.metadata,
            )
        self.mutations = mutations
        self.sort()
        self._keep_iedge_flags(kept_flags)
        return node_map

    def _alleles_inherited_across(self, time):
        """
        Work out the mutations needed by :meth:`decapitate` to keep the haplotypes of
        nodes younger than ``time`` unchanged. Requires the tables to form a valid GIG.

        Returns a tuple ``(replacements, superseded)``. ``replacements`` is a dict
        mapping ``(node, chromosome, position)`` to the allele that should be recorded
        by a new (unknown-time) mutation above that node, to precede any mutations that
        are kept at that node and position. These record:

        1. The effect of mutations at least as old as ``time`` above nodes younger than
           ``time`` (these mutations are removed by decapitation). Only the last such
           mutation at a node and position is needed.
        2. Otherwise, the alleles inherited through iedges from parents at least as old
           as ``time`` (these iedges are removed by decapitation). Missing alleles are
           omitted.

        ``superseded`` is a list of the IDs of mutations that precede (in table order)
        the last removed mutation at the same node and position. Their effect is
        overwritten by that mutation, so they should also be removed, as otherwise they
        would follow the replacement.
        """
        from .graph import Graph

        node_time = self.nodes.time
        complements = self.allele_complements
        mutations = self.mutations
        replacements = {}
        last_removed = {}
        # (marks change no base, so they need no replacement, and supersede nothing)
        is_mark = (mutations.flags & MUTATION_IS_MARK) != 0
        removed = (mutations.time >= time) & (node_time[mutations.node] < time) & ~is_mark
        for i in np.flatnonzero(removed):  # in table order, so the last one wins
            m = mutations[i]
            key = (m.node, m.chromosome, m.position)
            last_removed[key] = i
            replacements[key] = m.derived_state
        superseded = []
        if len(last_removed) > 0:
            nodes = np.unique([key[0] for key in last_removed])
            for j in np.flatnonzero(np.isin(mutations.node, nodes) & ~is_mark):
                key = (mutations.node[j], mutations.chromosome[j], mutations.position[j])
                if j < last_removed.get(key, -1):
                    superseded.append(j)

        gig = Graph(self.copy())
        for ie in gig.iedges:
            if node_time[ie.child] >= time or node_time[ie.parent] < time:
                continue
            known = gig._known_alleles(ie.parent, ie.parent_chromosome, ie.parent_min, ie.parent_max)
            to_child = PositionMap.from_iedge(ie).inverse()
            for x, allele in known.items():
                if to_child.is_reversing:
                    allele = complement_allele(allele, complements)
                replacements.setdefault((ie.child, ie.child_chromosome, to_child.position(x)), allele)
        return replacements, superseded

    @classmethod
    def from_tree_sequence(cls, ts, *, chromosome=0, record_provenance=True):
        """
        Create a Tables object from a :class:`tskit:tskit.TreeSequence`. To create a GIG
        directly, use :func:`Graph.from_tree_sequence` which simply wraps this method.

        Sites and mutations are converted as described in :ref:`sec_design_mutations`.
        Each mutation is placed above the same node, at the position of its site.
        Since a GIG has no sites table, each site's ancestral state becomes a mutation
        with unknown time above each root of the local tree at that position. Isolated
        nodes (roots with no children) get no such mutation, so their state is missing
        data, matching the default treatment of isolated samples in tskit.

        The tree sequence's top-level metadata (decoded by its schema) becomes
        :attr:`metadata`, and so does the metadata of each node, individual and
        mutation, unchanged, except that empty metadata (``b""``, what _tskit_ stores
        for no metadata) with no schema becomes ``None``. Any reference sequence in the tree sequence is not
        converted. So unlike
        :meth:`tskit:tskit.TreeSequence.alignments`, haplotypes from the GIG have missing
        data (rather than reference bases) at positions without sites.

        The tree sequence's provenance records are copied, and a record of the conversion
        is added (unless ``record_provenance`` is False, e.g. for code that records a
        conversion of its own).

        :param tskit.TreeSequence ts: The tree sequence on which to base the Tables
            object. Site positions must be integers.
        :param int chromosome: The chromosome ID to use for all interval edges and
            mutations: a non-negative integer (default: 0)
        :param bool record_provenance: If True (default), add a record of the conversion
        :return: A Tables object representing the tree sequence
        :rtype: Tables
        """
        # Checked here, as the iedges are flagged as valid below without being checked
        if int(chromosome) != chromosome or chromosome < 0:
            raise ValueError(f"The chromosome ID must be a non-negative integer, not {chromosome!r}")
        ts_tables = ts.tables
        tables = cls(
            time_units=ts.time_units,
            initial_sizes={
                "nodes": ts.num_nodes,
                "iedges": ts.num_edges,
                "individuals": ts.num_individuals,
            },
        )
        tables.metadata = decode_tskit_metadata(ts.metadata, ts.metadata_schema)
        if ts_tables.migrations.num_rows > 0:
            raise NotImplementedError
        site_positions = ts_tables.sites.position
        if not np.all(np.floor(site_positions) == site_positions):
            raise ValueError("Site positions must be integers to convert to a GIG")
        if ts_tables.populations.num_rows > 1:
            # If there is only one population, ignore it
            raise NotImplementedError
        for row in ts_tables.nodes:
            obj = dataclasses.asdict(row)
            obj["metadata"] = decode_tskit_metadata(obj["metadata"], ts_tables.nodes.metadata_schema)
            tables.nodes.append(obj)
        for row in ts_tables.edges:
            obj = dataclasses.asdict(row)
            obj["parent_chromosome"] = obj["child_chromosome"] = chromosome
            tables.iedges.append(obj)  # (raises an error if coordinates are not integers)
        for row in ts_tables.individuals:
            obj = dataclasses.asdict(row)
            obj["metadata"] = decode_tskit_metadata(obj["metadata"], ts_tables.individuals.metadata_schema)
            tables.individuals.append(obj)
        if ts.num_sites > 0:
            for tree in ts.trees():
                if tree.num_sites == 0:
                    continue
                # Roots with children (excluding the virtual root at the end of the arrays)
                parent = tree.parent_array[:-1]
                num_children = tree.num_children_array[:-1]
                roots = np.flatnonzero((parent == NULL) & (num_children > 0))
                for site in tree.sites():
                    position = int(site.position)
                    # Ancestral states first: the (stable) sort keeps them before any
                    # other mutations at the same node and position
                    for root in roots:
                        tables.mutations.add_row(root, position, site.ancestral_state, chromosome=chromosome)
                    for mut in site.mutations:
                        tables.mutations.add_row(
                            mut.node,
                            position,
                            mut.derived_state,
                            chromosome=chromosome,
                            time=None if tskit.is_unknown_time(mut.time) else mut.time,
                            metadata=decode_tskit_metadata(mut.metadata, ts_tables.mutations.metadata_schema),
                        )
        for row in ts_tables.provenances:
            tables.provenances.append(row)
        if record_provenance:
            tables.provenances.add_row(
                provenance.make_record({"command": "from_tree_sequence", "chromosome": int(chromosome)})
            )
        tables.sort()
        # A valid tree sequence guarantees these properties of its edges (the
        # sort above guarantees the canonical iedge ordering flags)
        tables.iedges.set_bitflag(ValidityFlags.IEDGES_FROM_TSKIT)
        return tables

    def trim_to_ancestry(self, nodes=None):
        """
        Trim the iedges to the ancestry of the given nodes: remove the material of the
        iedges that none of them inherits, changing only the iedges table. The node table
        (including which nodes are flagged as samples), the mutations and the individuals
        are unchanged, so the nodes given needn't be samples, and aren't flagged as samples.
        This is :meth:`simplify` with ``iedges_only=True`` (which keeps every node wherever
        it is ancestral to the nodes given), like _tskit_'s ``simplify()`` with
        ``keep_unary=True`` and ``filter_nodes=False``.

        Only the ancestry of the nodes given is kept: a node flagged as a sample that isn't
        one of them can lose the material it inherits, and so change its haplotype.
        Mutations that none of the nodes inherits are kept, though unreachable from them:
        ``simplify(nodes, keep="ancestral")`` removes them, with the nodes no longer needed.

        :param list nodes: The IDs of the nodes whose ancestry is kept. If None (default),
            use the sample nodes.
        """
        self.simplify(nodes, iedges_only=True, record_provenance=False)

    def keep_intervals(self, node, intervals, *, chromosome=0, align_coordinates=False):
        """
        Keep only the material that shares its ancestry with the given intervals of one
        genome, removing the rest of each iedge (and the mutations at the positions
        removed). The intervals are traced up to where their positions have no parent,
        and everything that descends from there is kept, in every genome: so a
        duplicated copy of a region is kept, as are inverted copies, and a genome that
        has lost the region keeps nothing of it. The genome needn't be a sample: it can be
        any node, including one with no parents, whose intervals are then kept wherever they
        descend. For example, to keep only the copies of a transposable element, give the
        element's interval of its node of origin (see
        :func:`~giglib.tools.annotations.anchored`). Nodes are unchanged, so nodes that keep
        nothing remain, with no iedges: :meth:`simplify` removes those that aren't samples,
        but keeps every sample it is given, so leave out of its samples any that keep
        nothing, if they aren't wanted. As in _tskit_'s ``keep_intervals()``, coordinates
        are unchanged by default: use :meth:`trim` to remove the space left at the left of
        each genome, or ``align_coordinates`` (below) to give the kept material new
        coordinates, aligned by inheritance.

        With ``align_coordinates=True``, the kept material is also given new coordinates,
        aligned to the *tops*: the kept positions with no parent, where the intervals were
        traced to. The positions of the tops that are used (passed on to a child, or with a
        mutation) are numbered consecutively on each chromosome, from 0, and every other
        genome then takes the new coordinates of the positions it inherits, following the
        iedges down. So genomes are aligned by their shared ancestry:

        * positions that are passed on to no one (e.g. an insertion that isn't kept, or
          positions of an ancestor that no kept material descends from) are closed up;
        * a stretch that a genome lacks (e.g. missing data) stays a hole;
        * material that a genome carries in a different order from its parent (a
          translocation) is put back in its parent's order.

        Keeping a region with ``align_coordinates=True`` therefore removes the insertions
        that some genomes have within it (e.g. of transposable elements, whose positions
        descend from elsewhere), and keeping the whole genome of the default homology root
        removes every insertion: if those and translocations are the only differences in
        length or order, the result is colinear. A :class:`ValueError` is raised if the kept
        material can't be aligned this way: if an inverted iedge is kept (inversions aren't
        undone), or if two positions of a genome would be given the same new coordinate (as
        by a duplication).

        If each genome has the region once, on the same chromosome, in the same orientation
        and with no insertions or deletions within it, then after :meth:`trim` the result is
        colinear, so it can be converted to a tree sequence (see
        :meth:`Graph.to_tree_sequence`). Only material that shares ancestry with the
        intervals of ``node`` is kept, whereas _tskit_'s ``keep_intervals()`` keeps every edge
        that overlaps them. So on a colinear GIG in which all material in the intervals
        descends from the same ancestors as ``node`` (e.g. a tree sequence with a single root
        over the region), ``keep_intervals()`` then ``trim()`` gives the same as _tskit_'s
        ``keep_intervals(intervals, simplify=False).trim()``, and keeping several intervals
        with ``align_coordinates=True`` gives the same, with the intervals joined up.

        :param int node: The ID of the node whose genome the intervals are on (any node,
            not only a sample)
        :param list intervals: A list of ``(left, right)`` intervals of the genome of
            ``node``
        :param int chromosome: The chromosome of ``node`` that the intervals are on
            (default: 0)
        :param bool align_coordinates: Whether to give the kept material new coordinates,
            aligned to the tops, as described above (default: False, leaving coordinates
            unchanged)
        """
        self._require_iedge_flags(ValidityFlags.IEDGES_FOR_TRACING, "keep_intervals()")
        if not 0 <= node < len(self.nodes):
            raise ValueError(f"Node {node} is not in the node table")
        for left, right in intervals:
            if not 0 <= left < right:
                raise ValueError(f"Interval ({left}, {right}) must have 0 <= left < right")
        kept_flags = self._order_independent_flags()
        times = self.nodes.time
        iedges = self.iedges

        # 1. Trace the intervals up (youngest node first, so a node is reached from all
        # its descendants before it is visited), to where their positions have no parent
        ancestral = {(node, chromosome): interval_sets.normalise(intervals)}
        tops = {}
        queue = [(times[node], node, chromosome)]
        while queue:
            _, u, c = heapq.heappop(queue)
            material = ancestral[(u, c)]
            covered = []
            for i in iedges.ids_for_child(u, chromosome=c):
                ie = iedges[i]
                covered.append((ie.child_left, ie.child_right))
                to_parent = PositionMap.from_iedge(ie)
                for left, right in interval_sets.overlapping(material, ie.child_left, ie.child_right):
                    ends = to_parent.interval(max(left, ie.child_left), min(right, ie.child_right))
                    key = (ie.parent, ie.parent_chromosome)
                    if key not in ancestral:
                        ancestral[key] = []
                        heapq.heappush(queue, (times[ie.parent], ie.parent, ie.parent_chromosome))
                    interval_sets.add(ancestral[key], min(ends), max(ends))
            top = interval_sets.subtract(material, interval_sets.normalise(covered))
            if top:
                tops[(u, c)] = top

        # 2. Trace down from there (oldest node first, so a node is reached from all its
        # ancestors before it is visited), keeping the parts of the iedges that carry it
        ids_for_parent = collections.defaultdict(list)
        for i, parent in enumerate(iedges.parent):
            ids_for_parent[int(parent)].append(i)
        kept = {key: list(material) for key, material in tops.items()}
        queue = [(-times[u], u, c) for u, c in tops]
        heapq.heapify(queue)
        pieces = collections.defaultdict(list)  # the parts of each iedge to keep
        while queue:
            _, u, c = heapq.heappop(queue)
            material = kept[(u, c)]
            for i in ids_for_parent[u]:
                ie = iedges[i]
                if ie.parent_chromosome != c:
                    continue
                to_child = PositionMap.from_iedge(ie).inverse()
                low, high = sorted((ie.parent_left, ie.parent_right))
                for left, right in interval_sets.overlapping(material, low, high):
                    ends = to_child.interval(max(left, low), min(right, high))
                    child_left, child_right = min(ends), max(ends)
                    pieces[i].append((child_left, child_right))
                    key = (ie.child, ie.child_chromosome)
                    if key not in kept:
                        kept[key] = []
                        heapq.heappush(queue, (-times[ie.child], ie.child, ie.child_chromosome))
                    interval_sets.add(kept[key], child_left, child_right)

        # 3. With align_coordinates, the new (aligned) coordinates of each genome's kept positions
        maps = None
        if align_coordinates:
            # Each position of a genome must have one parent, so one new coordinate
            self._require_iedge_flags(
                ValidityFlags.IEDGES_FOR_CHILD_NONOVERLAPPING, "keep_intervals(align_coordinates=True)"
            )
            maps = self._aligned_coordinates(pieces, tops)

        new_iedges = IEdgeTable()
        for i in sorted(pieces):
            ie = iedges[i]
            to_parent = PositionMap.from_iedge(ie)
            for child_left, child_right in sorted(pieces[i]):
                if maps is None:
                    parent_left, parent_right = to_parent.interval(child_left, child_right)
                    rows = [(child_left, child_right, parent_left, parent_right)]
                else:
                    # Each part of the piece has its parent's new coordinates
                    child_map = maps[(ie.child, ie.child_chromosome)]
                    rows = [
                        (new, new + right - left, new, new + right - left)
                        for left, right, new in _overlapping_entries(child_map, child_left, child_right)
                    ]
                for child_left_, child_right_, parent_left, parent_right in rows:
                    new_iedges.add_row(
                        ie.child,
                        ie.parent,
                        child_left=child_left_,
                        child_right=child_right_,
                        parent_left=parent_left,
                        parent_right=parent_right,
                        child_chromosome=ie.child_chromosome,
                        parent_chromosome=ie.parent_chromosome,
                        edge=ie.edge,
                    )
        new_mutations = MutationTable()
        for m in self.mutations:
            if interval_sets.contains(kept.get((m.node, m.chromosome), []), m.position):
                position = m.position
                if maps is not None:
                    ((left, _, new),) = _overlapping_entries(maps[(m.node, m.chromosome)], position, position + 1)
                    position = new + position - left
                new_mutations.add_row(
                    m.node,
                    position,
                    m.derived_state,
                    chromosome=m.chromosome,
                    time=None if is_unknown_time(m.time) else m.time,
                    flags=m.flags,
                    metadata=m.metadata,
                )
        self.iedges = new_iedges
        self.mutations = new_mutations
        self.sort()
        self._keep_iedge_flags(kept_flags)

    def _aligned_coordinates(self, pieces, tops):
        """
        The new coordinates of the kept material of :meth:`keep_intervals`, aligned to the
        tops: for each (node, chromosome), a sorted list of ``(left, right, new_left)``, each
        a stretch of the genome's kept positions and where it starts in the new coordinates.
        ``pieces`` gives the parts of each iedge that are kept (in child coordinates), and
        ``tops`` the kept positions that have no parent. Those that are used (passed to a
        child, or with a mutation) are numbered consecutively on each chromosome (all
        together, so that genomes whose coordinates agree stay aligned): the rest don't
        appear in the result. Every other kept part then takes its parent's new
        coordinates, going down the graph (oldest first, so a parent's are known before its
        children's).
        """
        times = self.nodes.time
        used = collections.defaultdict(list)  # the positions of the tops that are used
        for i, child_pieces in pieces.items():
            ie = self.iedges[i]
            key = (ie.parent, ie.parent_chromosome)
            if key in tops:
                to_parent = PositionMap.from_iedge(ie)
                used[key].extend(tuple(sorted(to_parent.interval(left, right))) for left, right in child_pieces)
        for m in self.mutations:
            if (m.node, m.chromosome) in tops:
                used[(m.node, m.chromosome)].append((m.position, m.position + 1))
        tops = {
            key: interval_sets.intersect(intervals, interval_sets.normalise(used[key]))
            for key, intervals in tops.items()
            if key in used
        }
        tops_on = collections.defaultdict(list)
        for (_, chromosome), intervals in tops.items():
            tops_on[chromosome].extend(intervals)
        numbered = {}  # chromosome: (the union of the tops' positions, where each stretch starts)
        for chromosome, intervals in tops_on.items():
            union = interval_sets.normalise(intervals)
            numbered[chromosome] = (union, [0, *itertools.accumulate(right - left for left, right in union)])
        maps = collections.defaultdict(list)
        for (u, chromosome), intervals in tops.items():
            union, starts = numbered[chromosome]
            for left, right in intervals:
                k = bisect.bisect_right(union, (left, math.inf)) - 1
                maps[(u, chromosome)].append((left, right, starts[k] + left - union[k][0]))
        for key, entries in maps.items():
            maps[key] = _merged_entries(entries)

        by_child = collections.defaultdict(list)
        for i in pieces:
            by_child[int(self.iedges.child[i])].append(i)
        for u in sorted(by_child, key=lambda u: -times[u]):
            keys = set()
            for i in by_child[u]:
                ie = self.iedges[i]
                if ie.parent_left > ie.parent_right:
                    raise ValueError(
                        f"Can't align coordinates: iedge {i} is inverted, so the kept material isn't colinear"
                    )
                offset = ie.parent_left - ie.child_left  # (from the child's coordinates to the parent's)
                parent_map = maps[(ie.parent, ie.parent_chromosome)]
                for child_left, child_right in pieces[i]:
                    for left, right, new in _overlapping_entries(parent_map, child_left + offset, child_right + offset):
                        maps[(u, ie.child_chromosome)].append((left - offset, right - offset, new))
                keys.add((u, ie.child_chromosome))
            for key in keys:
                maps[key] = _merged_entries(maps[key])  # (before u's children look them up)

        for (u, _), entries in maps.items():
            by_new = sorted(entries, key=lambda entry: entry[2])
            for (left, right, new), (next_left, _, next_new) in zip(by_new, by_new[1:]):
                if new + right - left > next_new:
                    position = left + next_new - new  # (the position of the first stretch at next_new)
                    raise ValueError(
                        f"Can't align coordinates: positions {position} and {next_left} of node {u} would both be at "
                        f"{next_new}, so the kept material isn't colinear (e.g. a duplication)"
                    )
        return maps

    def trim(self):
        """
        Remove the empty space at the left of each genome, as _tskit_'s ``trim()`` does,
        by shifting its coordinates down: e.g. after :meth:`keep_intervals`.

        The rule is to keep genomes aligned wherever the graph says explicitly that their
        coordinates are identical: genomes joined by an iedge with the same child and parent
        intervals are shifted together. No offset is worked out through other iedges (e.g.
        inversions, or iedges that shift positions), as a GIG has no global coordinate system
        to align them to.

        In _tskit_, every genome shares one coordinate system, so all are shifted by the
        same amount. In a GIG, each genome has its own coordinates, and the space at their
        left can differ (e.g. a region starts further right in a genome with a longer
        microsatellite before it). But shifting each genome by its own first position
        isn't right either: a genome that has only part of a region (e.g. an ancestor
        through which only part of it passes) starts further right than its relatives,
        and shifting it further would misalign positions that were aligned. So genomes
        joined by an iedge that keeps their coordinates (with the same child and parent
        intervals) are shifted together, by the smallest first position among them, and
        each genome on its own is shifted by its first position. The first position of a
        genome on a chromosome is the first with any material (in an iedge above or below
        it, or with a mutation above it).

        For example, a genome that has lost the first part of a region, or has it inverted,
        is shifted by its own first position, unless an aligned part joins it to its
        relatives, in which case they are shifted together, and may keep some space at their
        left. Colinear GIGs (e.g. from _tskit_) stay colinear: every genome connected to
        another through iedges is shifted by the same amount. Only groups of genomes with no
        iedges between them at all (e.g. a part of the graph unrelated to the rest) are shifted
        separately, each by its own first position. Empty space at the right needs no
        removing, as the length of a genome is worked out from its iedges (see
        :meth:`Graph.sequence_length`).
        Coordinates recorded in metadata (e.g. those of features recorded on nodes) are not
        changed.
        """
        kept_flags = self._order_independent_flags()
        # Group the genomes (on each chromosome) joined by iedges that keep their
        # coordinates, with a union-find structure
        # Check the references that sort() needs before changing anything, so that the
        # tables are left unchanged if they are wrong. (The validity flags could often skip
        # this, but it is a quick NumPy check, negligible next to the loops over every row
        # below; worth revisiting only if those are vectorized.)
        for column in (self.iedges.child, self.iedges.parent, self.mutations.node):
            if len(column) > 0 and (column.min() < 0 or column.max() >= len(self.nodes)):
                raise ValueError("Iedges or mutations refer to nodes that are not in the node table")
        # Union-find, with path compression and union by size, so that long chains of
        # iedges (e.g. from many recombinations) take near-linear time
        group_of = {}
        size = {}

        def group(key):
            root = key
            while group_of.setdefault(root, root) != root:
                root = group_of[root]
            while key != root:
                group_of[key], key = root, group_of[key]
            return root

        def join(a, b):
            a, b = group(a), group(b)
            if a != b:
                if size.get(a, 1) < size.get(b, 1):
                    a, b = b, a
                group_of[b] = a
                size[a] = size.get(a, 1) + size.get(b, 1)

        first = {}

        def material_at(key, x):
            first[key] = min(first.get(key, x), x)

        for ie in self.iedges:
            child, parent = (ie.child, ie.child_chromosome), (ie.parent, ie.parent_chromosome)
            material_at(child, ie.child_min)
            material_at(parent, min(ie.parent_left, ie.parent_right))
            if ie.child_left == ie.parent_left and ie.child_right == ie.parent_right:
                join(child, parent)
        for m in self.mutations:
            material_at((m.node, m.chromosome), m.position)
        group_first = {}
        for key, x in first.items():
            g = group(key)
            group_first[g] = min(group_first.get(g, x), x)
        shift = {key: group_first[group(key)] for key in first}

        new_iedges = IEdgeTable()
        for ie in self.iedges:
            child_shift = shift[(ie.child, ie.child_chromosome)]
            parent_shift = shift[(ie.parent, ie.parent_chromosome)]
            new_iedges.add_row(
                ie.child,
                ie.parent,
                child_left=ie.child_left - child_shift,
                child_right=ie.child_right - child_shift,
                parent_left=ie.parent_left - parent_shift,
                parent_right=ie.parent_right - parent_shift,
                child_chromosome=ie.child_chromosome,
                parent_chromosome=ie.parent_chromosome,
                edge=ie.edge,
            )
        new_mutations = MutationTable()
        for m in self.mutations:
            new_mutations.add_row(
                m.node,
                m.position - shift[(m.node, m.chromosome)],
                m.derived_state,
                chromosome=m.chromosome,
                time=None if is_unknown_time(m.time) else m.time,
                flags=m.flags,
                metadata=m.metadata,
            )
        self.iedges = new_iedges
        self.mutations = new_mutations
        self.sort()
        self._keep_iedge_flags(kept_flags)

    def simplify(self, samples=None, *, horizon=None, keep=None, iedges_only=False, record_provenance=True):
        """
        Simplify the tables in place, keeping only what is needed to describe the
        ancestry of the samples: the samples, and the branch points of the local trees
        (see :ref:`sec_design_simplification_branch_points`). Each position of a genome
        inherits from a single position of a single parent, so the lineages of the
        samples' positions form a tree. A node is kept in the regions where lineages of
        sample positions merge, either from different children, or through two iedges of
        the same child (a copy, e.g. the parent of a tandem duplication). Elsewhere it is
        bypassed, by composing the iedges above and below it, and a node that is not a
        branch point anywhere is removed. A node is also kept where a lineage ends without
        merging (at a root, or a node that doesn't inherit those positions), so that every
        sample position still has an iedge above it. This is a generalisation of _tskit_'s
        ``simplify()``, with ``keep_input_roots=True``.

        The ancestry of the samples is unchanged:

        * their haplotypes are the same, including missing data. A GIG has no record of
          genome lengths (:meth:`Graph.sequence_length` is the furthest position known from
          the iedges and mutations), so the one exception is a sample whose genome was
          only known to be longer from descendants that are removed: it can become shorter,
          losing only missing data;
        * their homology is the same, as found by :meth:`find_homology` in every mode
          (after relabelling the nodes);
        * simplifying again changes nothing.

        Mutations above a bypassed region of a node are moved down to the node below it
        that is kept (complemented if the path between them includes an odd number of
        inversions), and mutations at positions with no descendant samples are removed.
        The individuals table is unchanged.

        With a ``horizon`` (*restricted simplification*), lineages are only traced back to
        it: the nodes at or above the horizon (as old as it, or older) are kept unchanged,
        with their iedges and mutations, and material arriving at them from below is
        inherited from them, as from a sample. So below the horizon, the result is as if
        they were samples, and above it, nothing is removed. This avoids re-tracing a
        history that doesn't change, such as the msprime-generated history of the founders
        of a forward simulation, which is needed for their homology (see
        :ref:`sec_design_simplification_horizon`): set the horizon at the founders' time,
        and simplify fully (without one) from time to time, and at the end.

        With ``keep="ancestral"``, no node is bypassed: every node is kept wherever it is
        ancestral to the samples (like _tskit_'s ``keep_unary=True``), so mutations are
        never moved, only removed where no sample inherits them, and only nodes that
        aren't ancestral to the samples at all are removed. With ``iedges_only=True``, only
        the iedges table changes: the nodes (and their IDs, and sample flags), mutations and
        individuals are unchanged, so mutations that no sample inherits are kept. This
        needs ``keep="ancestral"`` (bypassing a node would move its mutations), and is what
        :meth:`trim_to_ancestry` does.

        :param list samples: The node IDs of the samples to simplify with respect to. In
            the result, these are the first nodes, in this order, and are the only nodes
            flagged as samples (unless ``iedges_only`` is True, when the node table is
            unchanged, so these are just the nodes whose ancestry is kept). If None
            (default), use the current sample nodes.
        :param float horizon: The time back to which lineages are traced: nodes at least
            this old are kept unchanged, with their iedges and mutations. If None (default),
            lineages are traced to the roots.
        :param str keep: Where the nodes ancestral to the samples are kept:
            ``"coalescent"``, only where they are branch points (and where lineages end), or
            ``"ancestral"``, wherever they are ancestral to the samples. If None (default),
            ``"ancestral"`` if ``iedges_only`` is True, and ``"coalescent"`` otherwise.
        :param bool iedges_only: If True, change only the iedges table (default: False)
        :param bool record_provenance: If True (default), add a record of this operation
            to the provenance table. Code that simplifies often, e.g. a simulator every few
            generations, can turn this off, and record its own operation instead.
        :return: For each node of the original tables, its ID in the simplified tables, or
            ``NULL`` if it was removed (with ``iedges_only``, its own ID)
        :rtype: numpy.ndarray
        """
        if samples is not None:
            samples = [int(u) for u in samples]  # (once, as it may be an iterator)
        node_map = self._simplify(samples, horizon, keep, iedges_only)
        if record_provenance:
            parameters = {
                "command": "simplify",
                "samples": samples,
                "horizon": horizon,
                "keep": keep,
                "iedges_only": iedges_only,
            }
            self.provenances.add_row(provenance.make_record(parameters))
        return node_map

    def _simplify(self, samples, horizon, keep, iedges_only):
        if keep is None:
            keep = "ancestral" if iedges_only else "coalescent"
        if keep not in ("coalescent", "ancestral"):
            raise ValueError(f'keep must be "coalescent" or "ancestral", not {keep!r}')
        if iedges_only and keep != "ancestral":
            raise ValueError(
                'iedges_only=True needs keep="ancestral": bypassing a node would move its mutations to other nodes'
            )
        self._require_iedge_flags(ValidityFlags.IEDGES_FOR_TRACING, "simplify()")
        # A mutation moved down to a node below its own is at least as old as that node,
        # and still younger than its parent there (the next kept ancestor, as old as its
        # original parent, or older), and moved mutations are added oldest first, so the
        # mutations' flags still hold
        kept_mutation_flags = self._current_mutation_flags()
        if samples is None:
            samples = self.sample_nodes()
        old_nodes, old_iedges, old_mutations = self.nodes, self.iedges, self.mutations
        samples = [int(u) for u in samples]
        if len(set(samples)) != len(samples):
            raise ValueError("The samples must be distinct")
        for u in samples:
            if not 0 <= u < len(old_nodes):
                raise ValueError(f"Sample {u} is not a node ID")
        node_map = np.full(len(old_nodes), NULL, dtype=np.int64)
        # The output tables start as large as the input ones, which they replace, so that
        # they rarely need to grow (with a horizon, they are about as large)
        nodes = NodeTable(initial_size=old_nodes._num_preallocated_rows)

        def output_node(u, is_sample):
            # The ID of node u in the simplified tables, adding it if needed
            if iedges_only:
                return u  # (the node table is unchanged)
            if node_map[u] == NULL:
                row = old_nodes[u]
                flags = row.flags | NODE_IS_SAMPLE if is_sample else row.flags & ~NODE_IS_SAMPLE
                node_map[u] = nodes.add_row(row.time, flags=flags, individual=row.individual, metadata=row.metadata)
            return int(node_map[u])

        if iedges_only:
            node_map = np.arange(len(old_nodes), dtype=np.int64)
        for u in samples:
            output_node(u, is_sample=True)

        # Nodes at or above the horizon are kept unchanged, copied as whole columns, after
        # the samples (which may include some of them)
        if horizon is None:
            above_horizon = np.zeros(len(old_nodes), dtype=bool)
        else:
            above_horizon = old_nodes.time >= horizon
        ids = np.flatnonzero(above_horizon & (node_map == NULL))
        if len(ids) > 0:
            rows = old_nodes._data[ids]  # (a copy)
            rows["flags"] &= ~np.uint32(NODE_IS_SAMPLE)
            start = nodes._append_rows(rows, [list(old_nodes._extra_data[u]) for u in ids.tolist()])
            node_map[ids] = np.arange(start, start + len(ids))

        # The ancestral material at each node: for each chromosome of the node, a dict
        # mapping (output node, output chromosome, map) to a list of intervals of the
        # node's genome, where the map is the PositionMap from the node's coordinates to
        # the output node's. So the intervals are ancestral to the output node's positions
        # that they map to. The lists are filled as material is passed up from children.
        material = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
        identity = PositionMap(1, 0)
        iedge_rows = []
        mutation_rows = []
        mutation_origins = []  # for each mutation row, (time of its original node, original ID)

        def add_iedge(key, parent, parent_chromosome, left, right):
            # An output iedge, by which the output node of ``key`` inherits the interval
            # [left, right) of ``parent`` (on ``parent_chromosome``), through the key's map
            child, child_chromosome, to_child = key
            child_ends = to_child.interval(left, right)
            parent_ends = (left, right)
            if child_ends[0] > child_ends[1]:
                # Child intervals increase: reverse the parent's interval instead
                child_ends, parent_ends = child_ends[::-1], parent_ends[::-1]
            iedge_rows.append(
                dict(
                    child=child,
                    parent=parent,
                    child_left=int(child_ends[0]),
                    child_right=int(child_ends[1]),
                    parent_left=int(parent_ends[0]),
                    parent_right=int(parent_ends[1]),
                    child_chromosome=child_chromosome,
                    parent_chromosome=parent_chromosome,
                )
            )

        def inherit_all(arriving, out):
            # All the material arriving at a kept node (output node ``out``) is inherited
            # from it
            for chromosome, keys in arriving.items():
                for key, intervals in keys.items():
                    for left, right in interval_sets.normalise(intervals):
                        add_iedge(key, out, chromosome, left, right)

        sample_set = set(samples)
        # Visit the nodes from the youngest to the oldest (in order of ID, at equal times)
        for u in np.lexsort((np.arange(len(old_nodes)), old_nodes.time)):
            u = int(u)
            if u not in material and u not in sample_set:
                continue
            arriving = material.pop(u, {})
            if above_horizon[u]:
                # Lineages end at the horizon: u is kept, and its own iedges and mutations
                # are copied below
                inherit_all(arriving, int(node_map[u]))
                continue
            # The material that u passes up: for each of u's chromosomes, a dict mapping keys
            # (as above) to sets of intervals
            passing_up = {}
            if u in sample_set:
                # A sample is kept: the material from its descendants is inherited from it,
                # and it passes up its whole genome
                out = int(node_map[u])
                inherit_all(arriving, out)
                for chromosome in old_iedges.chromosomes_as_child(u):
                    passing_up[chromosome] = {(out, chromosome, identity): [(0, math.inf)]}
            elif keep == "ancestral":
                # u is kept wherever material arrives: it is inherited from u, which passes
                # up all of it
                out = output_node(u, is_sample=False)
                inherit_all(arriving, out)
                for chromosome, keys in arriving.items():
                    intervals = [interval for key_intervals in keys.values() for interval in key_intervals]
                    passing_up[chromosome] = {(out, chromosome, identity): interval_sets.normalise(intervals)}
            else:
                for chromosome, keys in arriving.items():
                    sets = {key: interval_sets.normalise(intervals) for key, intervals in keys.items()}
                    # The positions of u that it inherits: lineages end at u elsewhere
                    inherited = interval_sets.normalise(
                        [
                            (old_iedges[ie_id].child_left, old_iedges[ie_id].child_right)
                            for ie_id in old_iedges.ids_for_child(u, chromosome=chromosome)
                        ]
                    )
                    here = collections.defaultdict(list)
                    # Where more than one lineage arrives, u is a branch point: keep u
                    # there, inherited by each of them. (Finding these positions by
                    # counting, then intersecting each lineage with them, rather than
                    # cutting u's genome into pieces covered by the same lineages, keeps
                    # the work proportional to the number of intervals: where many
                    # lineages meet, e.g. at a common ancestor of many genomes, there are
                    # many pieces, and each lineage would be cut at all of them.)
                    branch_points = interval_sets.covered_more_than_once(sets)
                    if branch_points:
                        out = output_node(u, is_sample=False)
                        here[(out, chromosome, identity)].extend(branch_points)
                    for key, intervals in sets.items():
                        # Only the branch points (and inherited intervals) within the span
                        # of this lineage's intervals are compared with them, so that each
                        # lineage doesn't scan all those at u
                        span = (intervals[0][0], intervals[-1][1])
                        nearby = interval_sets.overlapping(branch_points, *span)
                        if nearby:
                            for left, right in interval_sets.intersect(intervals, nearby):
                                add_iedge(key, out, chromosome, left, right)
                        alone = interval_sets.subtract(intervals, nearby)
                        if not alone:
                            continue
                        # Where the lineage ends here without merging, keep u (like
                        # tskit's keep_input_roots), as otherwise the positions would
                        # have no iedge, and a sample could lose the end of its genome
                        # (e.g. missing data at the end)
                        ended = interval_sets.subtract(alone, interval_sets.overlapping(inherited, *span))
                        if ended:
                            out = output_node(u, is_sample=False)
                            for left, right in ended:
                                add_iedge(key, out, chromosome, left, right)
                            here[(out, chromosome, identity)].extend(ended)
                        # Elsewhere, not a branch point: bypass u, passing the material
                        # straight up
                        passed = interval_sets.subtract(alone, ended)
                        if passed:
                            here[key].extend(passed)
                    passing_up[chromosome] = {
                        key: interval_sets.normalise(intervals) for key, intervals in here.items()
                    }

            # Move u's mutations to the output node whose material covers them (u itself,
            # if u is kept there), or remove them if no material covers them. A sample keeps
            # all its mutations (even on chromosomes it doesn't pass up, e.g. as a root).
            for i in [] if iedges_only else old_mutations.ids_for_node(u):
                m = old_mutations[i]
                if u in sample_set:
                    keys = {(int(node_map[u]), m.chromosome, identity): [(0, math.inf)]}
                else:
                    keys = passing_up.get(m.chromosome, {})
                for (out, out_chromosome, to_out), intervals in keys.items():
                    if interval_sets.contains(intervals, m.position):
                        derived_state = m.derived_state
                        if to_out.is_reversing and not m.is_mark():  # (a mark has no allele)
                            derived_state = complement_allele(derived_state, self.allele_complements)
                        # (with the time of the node it was above, to order it below)
                        mutation_rows.append(
                            dict(
                                node=out,
                                position=int(to_out.position(m.position)),
                                derived_state=derived_state,
                                chromosome=out_chromosome,
                                time=m.time,
                                flags=m.flags,
                                metadata=m.metadata,
                            )
                        )
                        mutation_origins.append((old_nodes.time[u], i))
                        break

            # Pass the material up through the iedges above u. The pieces of material that u
            # passes up on a chromosome don't overlap: a sample passes up one piece, its whole
            # genome, and otherwise, where two or more lineages overlap, u is a branch point
            # and passes up its own material (with the ends of lineages), while each lineage
            # passes up only where it is alone. So, in order of position, the pieces' right
            # ends are in order too, and each iedge finds the pieces it overlaps by bisection
            # in a single list of them all. (Searching each lineage's pieces in turn, for each
            # iedge, would take time proportional to the number of lineages times the number
            # of iedges, although most pairs don't meet: both grow with the genome length and
            # the population.)
            for chromosome, keys in passing_up.items():
                pieces = sorted((left, right, key) for key, intervals in keys.items() for left, right in intervals)
                rights = [right for _, right, _ in pieces]
                for ie_id in old_iedges.ids_for_child(u, chromosome=chromosome):
                    ie = old_iedges[ie_id]
                    to_parent = PositionMap.from_iedge(ie)
                    from_parent = to_parent.inverse()
                    parent_keys = {}  # for each key, the key of the material passed to the parent
                    i = bisect.bisect_right(rights, ie.child_left)
                    while i < len(pieces) and pieces[i][0] < ie.child_right:
                        left, right, key = pieces[i]
                        i += 1
                        if key not in parent_keys:
                            out, out_chromosome, to_out = key
                            parent_keys[key] = (out, out_chromosome, from_parent.then(to_out))
                        # The part of this piece that the iedge passes to the parent
                        left, right = max(left, ie.child_left), min(right, ie.child_right)
                        ends = to_parent.interval(left, right)
                        material[ie.parent][ie.parent_chromosome][parent_keys[key]].append((min(ends), max(ends)))

        iedges = IEdgeTable(initial_size=old_iedges._num_preallocated_rows)
        for row in iedge_rows:
            iedges.add_row(**row)
        ids = np.flatnonzero(above_horizon[old_iedges.child])  # (so their parents are above it too)
        if len(ids) > 0:
            rows = old_iedges._data[ids]  # (a copy)
            rows["child"] = node_map[rows["child"]]
            rows["parent"] = node_map[rows["parent"]]
            iedges._append_rows(rows)
        if iedges_only:
            self.iedges = iedges
            self._sort_iedges()
            self._squash_simplified(horizon)
            self._keep_mutation_flags(kept_mutation_flags)
            self.validate()
            return node_map
        # Mutations moved down to a node are older than that node's own mutations, so must
        # come before them (at the same position): add them from the oldest original node
        # (the sort below is stable, so keeps this order at each node and position)
        mutations = MutationTable(initial_size=old_mutations._num_preallocated_rows)
        for _, row in sorted(zip(mutation_origins, mutation_rows), key=lambda pair: (-pair[0][0], pair[0][1])):
            mutations.add_row(**row)
        # (mutations are only ever moved down, so those above nodes at or above the horizon
        # stay where they are)
        ids = np.flatnonzero(above_horizon[old_mutations.node])
        if len(ids) > 0:
            rows = old_mutations._data[ids]  # (a copy)
            rows["node"] = node_map[rows["node"]]
            mutations._append_rows(rows, [list(old_mutations._extra_data[i]) for i in ids.tolist()])
        self.nodes, self.iedges, self.mutations = nodes, iedges, mutations
        self.sort()
        self._squash_simplified(horizon)
        self._keep_mutation_flags(kept_mutation_flags)
        self.validate()
        return node_map

    def _squash_simplified(self, horizon):
        # Merge the iedges of the simplified tables that abut
        if horizon is None:
            self.iedges.squash()
        else:
            # Only the iedges below the horizon are merged: those at or above it are kept as
            # they were (node times are unchanged by simplifying)
            self.iedges._squash(mergeable=self.nodes.time[self.iedges.child] < horizon)

    def remove_non_ancestral_nodes(self):
        """
        Subset the node table to remove any nonsample nodes that are not referenced
        in the iedges table. Mutations above removed nodes are also removed, and the
        node IDs of the remaining mutations are updated.
        """
        self._check_not_frozen()
        # Requires the child and parent IDs to refer to existing nodes
        self._require_iedge_flags(ValidityFlags.IEDGES_PARENT_OLDER_THAN_CHILD, "remove_non_ancestral_nodes()")
        keep_nodes = np.zeros(len(self.nodes), dtype=bool)
        keep_nodes[self.iedges.child] = True
        keep_nodes[self.iedges.parent] = True
        mapping = np.where(keep_nodes)[0]
        inv_mapping = -np.ones(len(self.nodes), dtype=np.int64)
        inv_mapping[mapping] = np.arange(len(mapping))
        self.nodes._datastore[: len(mapping)] = self.nodes._datastore[mapping]
        self.nodes._data = self.nodes._datastore[: len(mapping)]
        ed = self.nodes._extra_data
        self.nodes._extra_data = [ed[i] for i in mapping]
        # Node times are unchanged, and the order of node IDs is kept, so the iedges'
        # node-time flags still hold if they did before
        nodes_were_checked = self.iedges._nodes_version == self.nodes._version
        self.nodes._changed()
        if nodes_were_checked:
            self.iedges._nodes_version = self.nodes._version

        iedges = self.iedges
        iedges._data["child"] = inv_mapping[iedges.child]
        assert np.all(iedges.child >= 0)
        iedges._data["parent"] = inv_mapping[iedges.parent]
        assert np.all(iedges.parent >= 0)

        # The rows are in the same order, so the index only needs renumbering: kept node
        # mapping[i] becomes node i (and removed nodes had no rows as children)
        iedges._child_rows = iedges._child_rows.renumbered(mapping)

        mutations = self.mutations
        if len(mutations) > 0:
            mutations._subset(np.flatnonzero(keep_nodes[mutations.node]))
            # The mapping preserves the order of node IDs, so the sort order is unchanged
            mutations._data["node"] = inv_mapping[mutations.node]
            mutations._rebuild_index()

        return mapping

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
        Find the homology between genomes ``u`` and ``v``: pairs of segments, one in each,
        that trace back to the same segment of a common ancestor, their most recent common
        ancestor (MRCA). This is homology by descent, recorded in the graph, not sequence
        similarity: homologous segments can have different sequences, and segments with the
        same sequence need not be homologous. See :ref:`sec_usage_homology`.

        If ``u`` and ``v`` are the same genome, this finds the homology between different
        positions of it (paralogous homology, e.g. between the copies of a duplicated
        region): each position's trivial homology with itself is left out.

        The ``mode`` says which homology to find. Each position of ``u`` (or ``v``) is traced
        back through its ancestors, and meets the lineages of positions of the other genome
        at their MRCAs, whether these are where the lineages split (allelic homology) or
        where a region was duplicated (paralogous homology):

        * ``"first_mrca"`` (the default): each lineage stops at the first MRCA that it
          reaches. This is the least work, and finds the homology that is usually wanted
          for placing crossovers. But it can miss the closest homology of some positions:
          e.g. if a region was duplicated in a common ancestor of ``u`` and ``v``, and
          ``v`` later lost one copy, the copy that ``v`` lost has no homology in ``v``
          through the duplication, as the lineage it would meet has already stopped.
        * ``"closest_homologues"``: the closest homologues of each position, i.e. its
          homologous positions in the other genome with the most recent MRCA (several, if
          tied), for each position of ``u`` and of ``v``. Lineages are traced as for
          ``"all"``, but only the closest homology of each position is reported, which is
          much less, as it excludes the *remote* homology through older ancestors. Tracing
          stops once every position still being traced has found homology (and
          ``time_cutoff`` can also limit the work).
        * ``"closest_homologues_of_u"``: as ``"closest_homologues"``, but only for the
          positions of ``u``: the homologous positions in ``v`` of each position of ``u``
          with the most recent MRCA. Tracing stops once every position of ``u`` being
          traced has found homology, so this is much less work when only some of ``u`` is
          traced (``u_left`` and ``u_right``). The closest homologues of a position of
          ``u`` don't depend on which other positions of ``u`` are traced (see
          :ref:`sec_design_recombination_sampling`).
        * ``"all"``: all the homology, through every common ancestor, each pair of
          positions at its MRCA. This can be much more work, and in the extreme (if every
          position descends from a single ancestral position) covers every pair of
          positions, so ``time_cutoff`` can be used to limit it.

        This needs the iedges to have the flags in
        :data:`~giglib.ValidityFlags.IEDGES_FOR_TRACING`, but only for the rows that have been
        validated, so it can be used on tables that are still growing (see
        :ref:`sec_validation`).

        :param int u: The first genome (node ID)
        :param int v: The second genome (node ID)
        :param str mode: Which homology to find: ``"first_mrca"``, ``"closest_homologues"``
            or ``"all"`` (see above)
        :param int u_chromosome: Only find homology on this chromosome of ``u``. If None
            (default), use all of ``u``'s chromosomes
        :param int v_chromosome: Only find homology on this chromosome of ``v``. If None
            (default), use all of ``v``'s chromosomes
        :param int u_left: Only find homology for the positions of ``u`` from this one
            (default 0). If ``u_left`` or ``u_right`` is given, ``u_chromosome`` must be too
        :param int u_right: Only find homology for the positions of ``u`` before this one
            (default: None, for the end of the chromosome)
        :param float time_cutoff: If given, only find homology whose MRCA is at most this
            old
        :return: The homologous segments, sorted by their position in ``u``
        :rtype: list(Homology)
        """
        modes = ("first_mrca", "closest_homologues", "closest_homologues_of_u", "all")
        if mode not in modes:
            raise ValueError(f"Unknown mode {mode!r}: must be one of {', '.join(modes)}")
        if not isinstance(u, (int, np.integer)) or not isinstance(v, (int, np.integer)):
            raise ValueError("u and v must be integers")

        # Only the iedges above u and v are read (using ids_for_child, which checks that
        # each node's iedges are validated), so the validated rows are enough
        self._require_iedge_flags(ValidityFlags.IEDGES_FOR_TRACING, "find_homology()", validated_rows=True)

        if (u_left != 0 or u_right is not None) and u_chromosome is None:
            raise ValueError("u_chromosome must be given with u_left or u_right")
        if u_right is None:
            u_right = math.inf
        if not 0 <= u_left < u_right:
            raise ValueError("u_left must be at least 0, and less than u_right")
        u_chromosomes = self.iedges.chromosomes_as_child(u) if u_chromosome is None else [u_chromosome]
        v_chromosomes = self.iedges.chromosomes_as_child(v) if v_chromosome is None else [v_chromosome]
        if time_cutoff is None:
            time_cutoff = np.inf
        # Use a dynamic stack, ordered by node time, as we hopefully will be visiting a
        # minority of nodes
        node_times = self.nodes.time
        stack = sortedcontainers.SortedDict(lambda k: -node_times[k])

        # The material of u and v traced up to each node. Intervals need tracking
        # separately if they have been transformed (inverted or coordinate-shifted), so
        # for each node, the stack stores *two* dicts, the first for the material of u and
        # the second for that of v. Each maps a chromosome of the node to a dict of lists
        # of (left, right) intervals in the node's coordinates (see giglib.intervals),
        # keyed by (to_original, original chromosome), where to_original is the
        # PositionMap from the coordinates of the node back to those of u (or v). If a node
        # has material in both dicts, positions of u and v can meet there, making it their
        # MRCA. Intervals are added to a node's lists as they arrive, and the lists are
        # tidied into sets of intervals once, when the node is visited.
        identity = PositionMap(1, 0)
        stack[u] = ({c: {(identity, c): [(u_left, u_right)]} for c in u_chromosomes}, {})
        if v not in stack:
            stack[v] = ({}, {})
        stack[v][1].update({c: {(identity, c): [(0, math.inf)]} for c in v_chromosomes})

        result = []
        # What has been reported so far. As nodes are visited from the most recent, a pair
        # of positions is first met at its MRCA. For mode "all": the positions of u already
        # reported, for each map from u to v (and pair of chromosomes), so that a pair isn't
        # reported again when it meets in older ancestors. For mode "closest_homologues":
        # the positions of u and of v (for each chromosome) with homology at a more recent
        # time ("found"), and at the time of the current node ("pending", added to "found"
        # once all the nodes at that time have been visited, so that ties are kept).
        reported = {"all": {}, "found": ({}, {}), "pending": ({}, {}), "time": -np.inf}

        u_visited = False
        while len(stack) > 0:
            node, (u_dict, v_dict) = stack.popitem()
            if node_times[node] > time_cutoff:
                break
            for material in (u_dict, v_dict):
                for interval_dict in material.values():
                    for key, intervals in interval_dict.items():
                        interval_dict[key] = interval_sets.normalise(intervals)
            if node_times[node] > reported["time"]:
                for found, pending in zip(reported["found"], reported["pending"]):
                    for chromosome, intervals in pending.items():
                        for left, right in intervals:
                            interval_sets.add(found.setdefault(chromosome, []), left, right)
                    pending.clear()
                reported["time"] = node_times[node]
                # In mode "closest_homologues", a pair is only reported if this is the
                # most recent MRCA of one of its positions. So once every position still
                # being traced (in u and in v) has found homology, nothing older can be
                # reported, and tracing can stop. In mode "closest_homologues_of_u", only
                # the positions of u count, but if u's chromosomes weren't given, some may
                # only be added when u is visited (see below), so it can't stop before then.
                if mode == "closest_homologues" or (
                    mode == "closest_homologues_of_u" and (u_chromosome is not None or u_visited)
                ):
                    sides = 2 if mode == "closest_homologues" else 1
                    # Lazily, so that checking stops at the first node with a position that
                    # hasn't found homology (usually the current one), without listing the
                    # whole stack, which grows with the genome
                    traced = itertools.chain([(u_dict, v_dict)], stack.values())
                    if not any(self._has_unfound(dicts[:sides], reported["found"][:sides]) for dicts in traced):
                        break
            # The chromosomes of u (or v) are found from the iedges above it, but it can
            # also have chromosomes without a parent (e.g. if it is a root). These only
            # matter if the other genome descends from it, i.e. if the other genome's
            # material reaches it, so add them (all of each one) when it is visited
            for genome, chromosome, own, other in (
                (u, u_chromosome, u_dict, v_dict),
                (v, v_chromosome, v_dict, u_dict),
            ):
                if node == genome and chromosome is None:
                    for c in other.keys() - own.keys():
                        own[c] = {(identity, c): [(0, math.inf)]}
            if node == u:
                u_visited = True
            for chrom in u_dict.keys() & v_dict.keys():
                # Cut the node's chromosome into pieces that each have the same material of
                # u and of v (there can be several of each, e.g. copies of a duplicated
                # region)
                # If u and v are the same genome, each position meets itself, along the same
                # route (the same key) on both sides: that trivial homology is left out. So
                # what has met here is recorded for each key, on each side, as a key may only
                # have met itself (e.g. if u and v are given different chromosomes)
                u_met, v_met = collections.defaultdict(list), collections.defaultdict(list)
                for left, right, u_keys, v_keys in interval_sets.pieces(u_dict[chrom], v_dict[chrom]):
                    for u_key in u_keys:
                        for v_key in v_keys:
                            if u == v and u_key == v_key:
                                continue
                            u_met[u_key].append((left, right))
                            v_met[v_key].append((left, right))
                            mrca_segment = Segment(left, right, chrom)
                            self._add_homology(result, reported, mode, node, mrca_segment, u_key, v_key)
                if mode == "first_mrca":
                    # Each lineage stops at its first MRCA: remove what has met here
                    for uv_dict, met in ((u_dict, u_met), (v_dict, v_met)):
                        for key, intervals in met.items():
                            uv_dict[chrom][key] = interval_sets.subtract(
                                uv_dict[chrom][key], interval_sets.normalise(intervals)
                            )

            # Transmit the remaining intervals upwards
            for ie_id in self.iedges.ids_for_child(node):
                # (As in simplify, the material is only passed up through the iedges it
                # overlaps.) Note this is more complex here
                # because we have to treat intervals with different
                # offsets / orientations separately
                ie = self.iedges[ie_id]
                parent = ie.parent
                to_parent = PositionMap.from_iedge(ie)
                from_parent = to_parent.inverse()
                for u_or_v, u_or_v_dict in enumerate((u_dict, v_dict)):
                    for chromosome, interval_dict in u_or_v_dict.items():
                        if chromosome != ie.child_chromosome:
                            continue
                        for (to_original, orig_chr), intervals in interval_dict.items():
                            key = (from_parent.then(to_original), orig_chr)
                            for left, right in intervals:
                                # The part of this interval that the iedge passes to the parent
                                left, right = max(left, ie.child_left), min(right, ie.child_right)
                                if left < right:
                                    p = to_parent.interval(left, right)
                                    if parent not in stack:
                                        stack[parent] = ({}, {})
                                    at_parent = stack[parent][u_or_v].setdefault(ie.parent_chromosome, {})
                                    at_parent.setdefault(key, []).append((min(p), max(p)))

        result.sort(key=lambda h: (h.u.chromosome, h.u.left, h.u.right, h.v.chromosome, h.v.left, h.v.right, h.mrca))
        return result

    def lineage(self, u, position, *, chromosome=0, until=None):
        """
        Trace a single position of genome ``u`` up through the graph, to the node at
        which it has no parent. Each position has one parent (if any), so this is a
        single path, whose length is the number of nodes the position passes through
        (whatever the length of the genome), and each step is a binary search of a
        node's iedges. See :ref:`sec_design_finding_homology`. Tracing can stop sooner,
        with ``until``: e.g. to trace many lineages only until they meet one traced
        already.

        This needs the iedges to have the flags in
        :data:`~giglib.ValidityFlags.IEDGES_FOR_TRACING`, and those of each child to be
        ordered by left position and non-overlapping, but only for the rows that have been
        validated.

        :param int u: The genome (node ID)
        :param int position: The position, in ``u``'s coordinates
        :param int chromosome: The chromosome of ``u`` (default 0)
        :param until: An optional container of :class:`NodePosition` objects: tracing stops
            at the first step after ``u`` itself whose ``node_position`` is in it, which is
            the last step returned (default: None, to trace to the end)
        :return: The steps of the lineage, starting with ``u`` itself
        :rtype: list(LineageStep)
        """
        self._require_iedge_flags(
            ValidityFlags.IEDGES_FOR_TRACING
            | ValidityFlags.IEDGES_WITHIN_CHILD_SORTED
            | ValidityFlags.IEDGES_FOR_CHILD_NONOVERLAPPING,
            "lineage()",
            validated_rows=True,
        )
        if position < 0:
            raise ValueError("position must be non-negative")
        return self._lineage(u, position, chromosome, until=until)

    def _lineage(self, u, position, chromosome, cache=None, until=None):
        """
        As :meth:`lineage` (without its checks). With a ``cache`` (a dict mapping a genome
        and chromosome to the lineage last traced from it, which this updates), the steps
        of the last lineage from ``u`` whose spans contain ``position`` are reused: every
        iedge up to them contains it too, so only the rest of the lineage is traced. A
        lineage cut short by ``until`` isn't a whole lineage, so the two can't be combined
        """
        assert cache is None or until is None
        steps = []
        if cache is not None:
            for step in cache.get((u, chromosome), ()):
                if not step.span.left <= position < step.span.right:
                    break
                steps.append(step._replace(position=step.to_node.position(position)))
            if self.iedges.num_validated < len(self.iedges):
                # Rows added since may not be valid: check the nodes whose steps are reused,
                # as tracing would (the last is checked when tracing continues from it)
                for step in steps[:-1]:
                    self.iedges._require_validated_for_child(step.node)
        if not steps:
            identity = PositionMap(1, 0)
            steps = [LineageStep(u, position, chromosome, NULL, Segment(0, math.inf, chromosome), identity)]
        node, x, node_chromosome, _, span, to_node = steps[-1]
        span = (span.left, span.right)
        # The flags are checked once, and the rows of each node as it is reached
        self.iedges._require_traceable_flags()
        while True:
            self.iedges._require_validated_for_child(node)
            ie_id = self.iedges._id_for_child_at(node, x, node_chromosome)
            if ie_id == NULL:
                break
            ie = self.iedges[ie_id]
            # The part of the traced genome that goes through this iedge too
            ends = to_node.inverse().interval(ie.child_left, ie.child_right)
            span = (max(span[0], min(ends)), min(span[1], max(ends)))
            to_parent = PositionMap.from_iedge(ie)
            to_node = to_node.then(to_parent)
            x = to_parent.position(x)
            node, node_chromosome = ie.parent, ie.parent_chromosome
            steps.append(LineageStep(node, x, node_chromosome, ie_id, Segment(*span, chromosome), to_node))
            if until is not None and NodePosition(node, Locus(x, node_chromosome)) in until:
                break
        if cache is not None:
            cache[(u, chromosome)] = steps
        return steps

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
        ``position`` of ``u``: the stretch around it that reaches a common ancestor of
        ``u`` and ``v`` (its MRCA with its homologue in ``v``) through the same iedges, so
        with the same map, as found from the *spans* of the two lineages (see
        :meth:`lineage`, and :ref:`sec_design_finding_homology`).

        * Without a ``guess``, the homologue is the closest homologue of ``position``
          (as in mode ``"closest_homologues_of_u"`` of :meth:`find_homology`, which this
          uses), so this traces the whole of ``v``. If there are several (e.g. copies
          of a duplicated region), the block is that of the first, in order of position
          in ``v``.
        * With a ``guess`` (a position of ``v``), the homologue is searched for locally:
          the lineages of ``position`` and the guess are traced up, and the guess
          corrected by the difference between their positions in the most recent node
          they share, until they meet at the same position. This costs about the depth
          of the graph per step, whatever the lengths of the genomes, but finds *a*
          homologue along the chain the guess starts on, which need not be the closest
          (e.g. if ``v`` has a more recent copy of the region elsewhere). Where the genomes
          are colinear, a guess in proportion to the genomes' lengths usually takes one
          step.

        :param int u: The first genome (node ID)
        :param int v: The second genome (node ID), which must be different from ``u``,
            or on a different chromosome
        :param int position: The position of ``u``
        :param int guess: A position of ``v`` from which to search locally, or None
            (default) to find the closest homologue
        :param int u_chromosome: The chromosome of ``u`` (default 0)
        :param int v_chromosome: The chromosome of ``v`` (default 0)
        :param int max_steps: The most guesses to try, when searching from a guess
            (default 20)
        :param dict cache: A dict in which to keep the last lineage traced from each
            genome, to reuse the part of it that a later call shares (e.g. when walking
            along a chain of blocks between the same genomes): pass the same dict to the
            calls, and an empty one to begin with. The results are the same, but only the
            part of each lineage that differs is traced. The cache is emptied if existing
            rows of the tables have changed since it was last used (rows added since are
            fine, and are checked for validity as without the cache). If None (default),
            every lineage is traced in full
        :param bool return_empty_stretch: If True (only with a ``guess``), also return, when no
            homologue is found, the stretch of ``u`` around ``position`` with no homology to
            be found from there: the positions from which a search, with the guess moved by
            the same amount, would make the same choices, so wouldn't find a homologue
            either (e.g. to skip the rest of an insertion in ``u``, or of a deletion in
            ``v``, when searching along a gap). It is safe to skip, but needn't include every
            position nearby from which nothing would be found. This changes what is returned
            (see below). Default False
        :return: The block, or None if no homologue is found. With ``return_empty_stretch``,
            a tuple ``(block, stretch)``: either ``(block, None)``, or ``(None, stretch)``,
            where ``stretch`` is a :class:`Segment` of ``u``
        :rtype: Homology or tuple(Homology, Segment)
        """
        if return_empty_stretch and guess is None:
            raise ValueError("return_empty_stretch needs a guess")
        if u == v and u_chromosome == v_chromosome:
            raise ValueError("u and v must be different genomes, or different chromosomes of one genome")
        self._require_iedge_flags(
            ValidityFlags.IEDGES_FOR_TRACING
            | ValidityFlags.IEDGES_WITHIN_CHILD_SORTED
            | ValidityFlags.IEDGES_FOR_CHILD_NONOVERLAPPING,
            "find_homology_block()",
            validated_rows=True,
        )
        if position < 0 or (guess is not None and guess < 0):
            raise ValueError("position and guess must be non-negative")
        if cache is not None:
            # The cache is emptied if existing rows have changed: if the iedge table has been
            # replaced (e.g. by simplifying, which renumbers nodes), or is that of other
            # tables, or if existing nodes have changed (as recorded for the mutations'
            # validity). Rows added since are fine: in valid tables, a new iedge can only add
            # a parent where a lineage ended, and tracing continues from the last step reused
            # (and rows that haven't been validated are checked as tracing would, see _lineage).
            # (Sorting can change the IDs of the iedges in reused steps, which blocks don't use.)
            version = (self.iedges._serial, self.nodes._version)
            if cache.get(None) != version:
                cache.clear()
                cache[None] = version
        x_path = self._lineage(u, position, u_chromosome, cache)
        x_steps = {(step.node, step.chromosome): step for step in x_path}
        if guess is None:
            records = self.find_homology(
                u,
                v,
                mode="closest_homologues_of_u",
                u_chromosome=u_chromosome,
                v_chromosome=v_chromosome,
                u_left=position,
                u_right=position + 1,
            )
            if len(records) == 0:
                return None
            h = min(records, key=lambda h: (h.v.chromosome, h.map.position(position)))
            y_path = self._lineage(v, h.map.position(position), h.v.chromosome, cache)
            y_step = next(s for s in y_path if (s.node, s.chromosome) == (h.mrca, h.mrca_segment.chromosome))
            return self._lineages_block(x_steps[(h.mrca, h.mrca_segment.chromosome)], y_step)

        # With return_empty_stretch, every condition that the search tests is recorded (see _Shifts), so
        # that where else it would find nothing can be worked out if it finds nothing
        shifts = None
        if return_empty_stretch:
            shifts = _Shifts()
            shifts.lineage(position, 1, x_path)
            shifts.interval(guess, 1, 0, math.inf)  # (a guess must not be negative)

        def nothing():
            if not return_empty_stretch:
                return None
            lo, hi = shifts.range(self)
            return None, Segment(max(position + lo, 0), position + hi + 1, u_chromosome)

        seen = {}  # each guess tried, and how it moves with ``position`` (see _Shifts)
        # Guesses to try if a guess's lineage doesn't meet that of ``position`` at all
        # (it is in a local tree whose ancestry doesn't reach it): just beyond the ends
        # of its span, where the local tree changes, moving outwards on both sides
        outwards = collections.deque()
        y, y_coefficient = guess, 1
        for _ in range(max_steps):
            seen[y] = y_coefficient
            y_path = self._lineage(v, y, v_chromosome, cache)
            if shifts is not None:
                shifts.lineage(y, y_coefficient, y_path)
            shared = next((step for step in y_path if (step.node, step.chromosome) in x_steps), None)
            if shared is None:
                if len(x_path) == 1:
                    # The position has no parent, so v can only meet it where v descends
                    # from u, and this guess's lineage doesn't: rather than search the rest
                    # of v (e.g. at each position of an insertion in u), give up
                    return nothing()
                if len(y_path) == 1:
                    # The guess has no parent: try the nearest positions of v that do
                    candidates = self._nearest_with_parents(v, y, v_chromosome)
                else:
                    left, right = y_path[-1].span[:2]
                    candidates = (left - 1, right)
                candidates = [z for z in candidates if z >= 0 and z != math.inf]
                if shifts is not None:
                    # (The candidates are the ends of the guess's lineage, so don't move with it)
                    for z in candidates:
                        shifts.equal(z, 0, seen)
                outwards.extend(z for z in candidates if z not in seen)
                if not outwards:
                    return nothing()
                y, y_coefficient = outwards.popleft(), 0
                continue
            x_step = x_steps[(shared.node, shared.chromosome)]
            # The position of v that reaches ``position``'s position in the shared node
            # through the same iedges as y (extrapolated, if it is outside y's span)
            homologue = shared.to_node.inverse().position(x_step.position)
            if shared.span.left <= homologue < shared.span.right:
                if homologue != y:
                    y_path = self._lineage(v, homologue, v_chromosome, cache)
                    shared = next(s for s in y_path if (s.node, s.chromosome) == (shared.node, shared.chromosome))
                block = self._lineages_block(x_step, shared)
                return (block, None) if return_empty_stretch else block
            # The homologue moves with ``position``, in the same or the opposite direction
            h_coefficient = shared.to_node.sign * x_step.to_node.sign
            if shifts is not None:
                shifts.interval(homologue, h_coefficient, shared.span.left, shared.span.right)
                shifts.interval(homologue, h_coefficient, 0, math.inf)
                shifts.equal(homologue, h_coefficient, seen)
            if homologue < 0 or homologue in seen:
                return nothing()
            y, y_coefficient = homologue, h_coefficient
        return nothing()

    def _lineage_extent(self, steps):
        """
        The stretch ``(left, right)`` of the traced genome, around the traced position, whose
        positions have the same lineage as it (``steps``, as returned by :meth:`lineage`):
        through the same iedges to the same node, where they have no parent either. That is
        the span of the last step, within the stretch of its node with no iedge around the
        position reached
        """
        top = steps[-1]
        ends = top.to_node.inverse().interval(*self._no_parent_around(top.node, top.position, top.chromosome))
        return max(top.span.left, min(ends)), min(top.span.right, max(ends))

    def _nearest_with_parents(self, u, position, chromosome):
        """
        The nearest positions of ``u`` on either side of ``position`` (which has no parent)
        that have a parent: the last position of the iedge before it, and the first of the
        iedge after it (if any)
        """
        left, right = self._no_parent_around(u, position, chromosome)
        nearest = []
        if left > 0:
            nearest.append(left - 1)
        if right != math.inf:
            nearest.append(right)
        return nearest

    def _no_parent_around(self, u, position, chromosome):
        """
        The stretch ``(left, right)`` of ``u`` around ``position`` (which has no parent) with
        no parent: from the end of the iedge before it (or 0), to the start of the iedge after
        it (or infinity). Found by bisecting ``u``'s rows on the chromosome, which are adjacent
        and ordered by left position, as tracing requires
        """
        self.iedges._require_validated_for_child(u)
        start, end = self.iedges._range_for_child(u, chromosome)
        i = start + int(np.searchsorted(self.iedges.child_left[start:end], position, side="right"))
        left = int(self.iedges.child_right[i - 1]) if i > start else 0
        right = int(self.iedges.child_left[i]) if i < end else math.inf
        return left, right

    @staticmethod
    def _lineages_block(x_step, y_step):
        """
        The block of homology through a node that two lineages reach (at ``x_step``, of
        u, and ``y_step``, of v, as returned by :meth:`lineage`) at the same position:
        the overlap of their spans, in the node's coordinates
        """
        x_ends = x_step.to_node.interval(x_step.span.left, x_step.span.right)
        y_ends = y_step.to_node.interval(y_step.span.left, y_step.span.right)
        left, right = max(min(x_ends), min(y_ends)), min(max(x_ends), max(y_ends))
        u_ends = x_step.to_node.inverse().interval(left, right)
        u_left, u_right = min(u_ends), max(u_ends)
        # The ends of the node and of v that correspond to u_left and u_right, in order
        node_ends = x_step.to_node.interval(u_left, u_right)
        v_ends = y_step.to_node.inverse().interval(*node_ends)
        return Homology(
            Segment(u_left, u_right, x_step.span.chromosome),
            Segment(*v_ends, y_step.span.chromosome),
            x_step.node,
            Segment(*node_ends, x_step.chromosome),
        )

    @staticmethod
    def _has_unfound(dicts, found):
        """
        Whether the material of u and of v at a node (``dicts``, as in the stack of
        :meth:`find_homology`) includes a position of u or v that is not in ``found`` (the
        positions of u and of v with homology found so far, for each chromosome)
        """
        for material, found_here in zip(dicts, found):
            for interval_dict in material.values():
                for (to_original, original_chromosome), intervals in interval_dict.items():
                    for left, right in intervals:
                        ends = to_original.interval(left, right)
                        original = [(min(ends), max(ends))]
                        if interval_sets.subtract(original, found_here.get(original_chromosome, [])):
                            return True
        return False

    @staticmethod
    def _add_homology(result, reported, mode, mrca, mrca_segment, u_key, v_key):
        """
        Add the homology between u and v through a segment of their MRCA to the result
        of :meth:`find_homology`, given the keys ``(to_original, original chromosome)`` of
        the material of u and v, where ``to_original`` maps from the MRCA's coordinates to
        those of u or v. In mode "all", only add the positions of u not already reported
        with the same map to v (as they met at a more recent MRCA). In mode
        "closest_homologues", only add pairs of positions for which this is the most
        recent homology of the position in u, or of the position in v, and in mode
        "closest_homologues_of_u", of the position in u.
        """
        (to_u, u_chr), (to_v, v_chr) = u_key, v_key
        u_to_mrca = to_u.inverse()
        u_to_v = u_to_mrca.then(to_v)
        u_ends = to_u.interval(mrca_segment.left, mrca_segment.right)
        u_left, u_right = int(min(u_ends)), int(max(u_ends))
        here = [(u_left, u_right)]
        if mode == "all":
            key = (u_to_v, u_chr, v_chr)
            already = reported["all"].get(key, [])
            new = interval_sets.subtract(here, already)
            for left, right in new:
                interval_sets.add(reported["all"].setdefault(key, []), left, right)
        elif mode == "closest_homologues_of_u":
            # The positions of u with no homology at a more recent time
            (u_found, _), (u_pending, _) = reported["found"], reported["pending"]
            new = interval_sets.subtract(here, u_found.get(u_chr, []))
            for left, right in new:
                interval_sets.add(u_pending.setdefault(u_chr, []), left, right)
        elif mode == "closest_homologues":
            (u_found, v_found), (u_pending, v_pending) = reported["found"], reported["pending"]
            # The positions of u, and those (in u's coordinates) whose homologues in v,
            # have no homology at a more recent time
            new = interval_sets.subtract(here, u_found.get(u_chr, []))
            v_ends = u_to_v.interval(u_left, u_right)
            v_to_u = u_to_v.inverse()
            for left, right in interval_sets.subtract([(min(v_ends), max(v_ends))], v_found.get(v_chr, [])):
                ends = v_to_u.interval(left, right)
                new = interval_sets.union(new, [(min(ends), max(ends))])
            for left, right in new:
                interval_sets.add(u_pending.setdefault(u_chr, []), left, right)
                ends = u_to_v.interval(left, right)
                interval_sets.add(v_pending.setdefault(v_chr, []), min(ends), max(ends))
        else:
            new = here
        for left, right in new:
            result.append(
                Homology(
                    Segment(int(left), int(right), u_chr),
                    Segment(*(int(x) for x in u_to_v.interval(left, right)), v_chr),
                    int(mrca),
                    Segment(*(int(x) for x in u_to_mrca.interval(left, right)), mrca_segment.chromosome),
                )
            )


def _merged_entries(entries):
    """
    A list of ``(left, right, new_left)`` entries, sorted by position, with adjacent ones
    merged where the new coordinates continue too: so a genome's map has a stretch for each
    jump in its new coordinates, not one for each of its iedges (otherwise each genome would
    inherit the breakpoints of all its ancestors' iedges)
    """
    merged = []
    for left, right, new in sorted(entries):
        if merged:
            last_left, last_right, last_new = merged[-1]
            if last_right == left and last_new + last_right - last_left == new:
                merged[-1] = (last_left, right, last_new)
                continue
        merged.append((left, right, new))
    return merged


def _overlapping_entries(entries, left, right):
    """
    The parts of ``[left, right)`` in the stretches of a sorted list of ``(left, right,
    new_left)`` entries (as :meth:`Tables._aligned_coordinates` gives), as entries
    themselves, found by bisection
    """
    k = max(bisect.bisect_right(entries, (left, math.inf, math.inf)) - 1, 0)
    found = []
    while k < len(entries) and entries[k][0] < right:
        entry_left, entry_right, new = entries[k]
        lo, hi = max(left, entry_left), min(right, entry_right)
        if lo < hi:
            found.append((lo, hi, new + lo - entry_left))
        k += 1
    return found
