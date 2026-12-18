from enum import IntFlag

import numpy as np
import tskit


class Const:
    # Node flags are uint32, like the node flags column, so that masks such as
    # ``flags & ~NODE_IS_SAMPLE`` work (NumPy 2 refuses a negative Python int here)
    NODE_IS_SAMPLE = np.uint32(tskit.NODE_IS_SAMPLE)
    NODE_IS_RE = np.uint32(1 << 19)  # marks recombination nodes, mainly for testing
    # Marks a *map node*, whose metadata has a recombination map, found by tracing (the
    # first of the bits 10-15 used by the core, see sec_design_recombination_map_nodes)
    NODE_HAS_RECOMBINATION_RATE = np.uint32(1 << 10)
    # Mutation flags follow the same rules for bits as node flags. Makes a mutation row a
    # *mark*, which records something about a point without changing the sequence (the
    # first of the bits 10-15 used by the core, see sec_design_mutations_marks)
    MUTATION_IS_MARK = np.uint32(1 << 10)

    #: The default NULL integer value, identical to :data:`tskit:tskit.NULL`
    NULL = tskit.NULL
    #: The value used for an unknown mutation time, identical to
    #: :data:`tskit:tskit.UNKNOWN_TIME`. As this is a NaN, test for it using
    #: :func:`giglib.is_unknown_time`, not ``==``.
    UNKNOWN_TIME = tskit.UNKNOWN_TIME
    ROOTWARDS = 0
    LEAFWARDS = 1


# There are quite a lot of validity flags, so these
# are kept separate from the other constants.
class ValidityFlags(IntFlag):
    r"""
    Flags involving validity of the GIG. Those starting with ``IEDGES\_`` are
    specific to the iedges table.
    """

    # GIG DEFINITIONAL REQUIREMENTS

    #: If set, iedge coordinates (``child_left``, ``child_right``, ``parent_left`` and
    #: ``parent_right``) and chromosome IDs (``child_chromosome`` and
    #: ``parent_chromosome``) are guaranteed to be non-negative. (All iedge values are
    #: integers, as :meth:`~giglib.tables.IEdgeTable.add_row` refuses others. Node IDs
    #: are guaranteed to be valid by :data:`IEDGES_PARENT_OLDER_THAN_CHILD`.)
    IEDGES_INTEGERS = 1

    #: If set, intervals are guaranteed finite and have parent span == child span
    IEDGES_INTERVALS = 1 << 1

    #: IF set, each genomic position in a child's chromosome is guaranteed to have
    #: only one interval above
    IEDGES_FOR_CHILD_NONOVERLAPPING = 1 << 2

    #: If set, all parents are older than their children, guaranteeing the GIG is acyclic
    #: (note this requires knowledge of the times in the nodes table). This flag also
    #: guarantees that the parent and child IDs are valid, i.e. that nodes with those
    #: IDs exist in the nodes table.
    IEDGES_PARENT_OLDER_THAN_CHILD = 1 << 3

    #: If set, iedges with the same edge_ID are guaranteed to have the same combination
    #: of parentID / childID. Note the inverse may not be true: iedges with the same
    #: parentID / childID can have different edge_IDs.
    IEDGES_SAME_CHILD_PARENT_FOR_EDGE = 1 << 4

    # IEDGE EFFICIENCY REQUIREMENTS (e.g. to define a canonical iedge order)

    #: Set if ``child_left`` < ``child_right`` (inversions can have
    #: ``parent_left`` > ``parent_right``)
    IEDGES_CHILD_INTERVAL_POSITIVE = 1 << 5

    #: Set if all iedges with the same child ID are adjacent in the table
    IEDGES_FOR_CHILD_ADJACENT = 1 << 6

    #: Set if within a set of iedges for the same child, iedges are ordered first
    #: by chromosome number
    IEDGES_FOR_CHILD_PRIMARY_ORDER_CHR_ASC = 1 << 7

    #: Set if, within a set of iedges for the same child & chromosome, iedges are ordered
    #: by left position
    IEDGES_FOR_CHILD_SECONDARY_ORDER_LEFT_ASC = 1 << 8

    #: Set if the adjacent rows for a child are ordered in descending order of child
    #: node time. Note that this requires knowledge of the times in the nodes table.
    IEDGES_PRIMARY_ORDER_CHILD_TIME_DESC = 1 << 9

    #: Set if iedges are ordered such that where iedge children are tied at the same
    #: time, iedges with the lowest child ID come first. Note that although this is often
    #: not algorithmically necessary, it helps to creates a canonical iedge ordering.
    IEDGES_SECONDARY_ORDER_CHILD_ID_ASC = 1 << 10

    #: All the iedge requirements
    IEDGES_ALL = (
        IEDGES_INTEGERS
        | IEDGES_INTERVALS
        | IEDGES_FOR_CHILD_NONOVERLAPPING
        | IEDGES_PARENT_OLDER_THAN_CHILD
        | IEDGES_CHILD_INTERVAL_POSITIVE
        | IEDGES_SAME_CHILD_PARENT_FOR_EDGE
        | IEDGES_FOR_CHILD_ADJACENT
        | IEDGES_FOR_CHILD_PRIMARY_ORDER_CHR_ASC
        | IEDGES_FOR_CHILD_SECONDARY_ORDER_LEFT_ASC
        | IEDGES_PRIMARY_ORDER_CHILD_TIME_DESC
        | IEDGES_SECONDARY_ORDER_CHILD_ID_ASC
    )

    # MUTATION REQUIREMENTS (see issue 182)

    #: Set if each mutation's node exists, and a known time is finite and at least the
    #: time of its node. This requires knowledge of the times in the nodes table.
    MUTATIONS_NODE_TIMES = 1 << 11

    #: Set if each mutation with a known time is younger than the parent of its node at its
    #: position, if there is one. This requires the times in the nodes table, and the iedges
    #: (so can be broken by adding iedges, as well as mutations).
    MUTATIONS_PARENT_TIMES = 1 << 12

    #: Set if, among the mutations at the same node, chromosome and position (a "stack"),
    #: those with known times are oldest first in table order (which says which came
    #: first)
    MUTATIONS_TIME_ORDERED = 1 << 13

    #: Set if all mutation positions and chromosome IDs are non-negative
    MUTATIONS_POSITIONS = 1 << 14

    #: Set if all mutations at the same node are adjacent in the table
    MUTATIONS_FOR_NODE_ADJACENT = 1 << 15

    #: Set if, within the mutations at the same node, mutations are ordered by chromosome
    MUTATIONS_FOR_NODE_ORDER_CHR_ASC = 1 << 16

    #: Set if, within the mutations at the same node and chromosome, mutations are ordered
    #: by position
    MUTATIONS_FOR_NODE_ORDER_POS_ASC = 1 << 17

    #: The order of the mutations needed to find those above a node (e.g. for decoding
    #: alleles), as given by :meth:`~giglib.Tables.sort`
    MUTATIONS_WITHIN_NODE_SORTED = (
        MUTATIONS_FOR_NODE_ADJACENT | MUTATIONS_FOR_NODE_ORDER_CHR_ASC | MUTATIONS_FOR_NODE_ORDER_POS_ASC
    )

    #: All the mutation requirements
    MUTATIONS_ALL = (
        MUTATIONS_NODE_TIMES
        | MUTATIONS_PARENT_TIMES
        | MUTATIONS_TIME_ORDERED
        | MUTATIONS_POSITIONS
        | MUTATIONS_WITHIN_NODE_SORTED
    )

    #: The mutation requirements that need the times in the node table
    MUTATIONS_COMBO_NODE_TABLE = MUTATIONS_NODE_TIMES | MUTATIONS_PARENT_TIMES

    #: All the requirements of a valid GIG, as needed to create a :class:`~giglib.Graph`:
    #: those of the iedges and of the mutations. See :ref:`sec_validation`.
    GIG = IEDGES_ALL | MUTATIONS_ALL

    # COMBINATIONS OF FLAGS

    #: The requirements that do not simply involve the iedge table, but also need the
    #: times in the node table. This includes the secondary ordering by child ID, as
    #: checking it requires knowing whether a row is at the same time as the previous one.
    IEDGES_COMBO_NODE_TABLE = (
        IEDGES_PARENT_OLDER_THAN_CHILD | IEDGES_PRIMARY_ORDER_CHILD_TIME_DESC | IEDGES_SECONDARY_ORDER_CHILD_ID_ASC
    )

    #: The combination of requirements that simply involve the iedge table and no linked tables
    IEDGES_COMBO_STANDALONE = IEDGES_ALL & ~IEDGES_COMBO_NODE_TABLE

    #: The combination of requirements that identify if edges for a give child are sorted.
    #: Some algorithms (e.g. iterating over edges for a child / chromosome
    #: only require sorting by child ID and within the child
    IEDGES_WITHIN_CHILD_SORTED = (
        IEDGES_FOR_CHILD_ADJACENT | IEDGES_FOR_CHILD_PRIMARY_ORDER_CHR_ASC | IEDGES_FOR_CHILD_SECONDARY_ORDER_LEFT_ASC
    )
    #: A stricter canonical order of iedge sorting
    IEDGES_SORTED = (
        IEDGES_WITHIN_CHILD_SORTED | IEDGES_PRIMARY_ORDER_CHILD_TIME_DESC | IEDGES_SECONDARY_ORDER_CHILD_ID_ASC
    )

    #: The requirements guaranteed by the edges of a valid tskit tree sequence, when each
    #: edge becomes an iedge with the same child and parent coordinates. (Converting a
    #: tree sequence with non-integer coordinates raises an error.) This does not include
    #: the sorting requirements, as tskit sorts edges differently.
    IEDGES_FROM_TSKIT = (
        IEDGES_INTEGERS
        | IEDGES_INTERVALS
        | IEDGES_FOR_CHILD_NONOVERLAPPING
        | IEDGES_PARENT_OLDER_THAN_CHILD
        | IEDGES_SAME_CHILD_PARENT_FOR_EDGE
        | IEDGES_CHILD_INTERVAL_POSITIVE
    )

    #: The requirements that don't depend on the order of the iedges in the table: they
    #: still hold if iedges are removed or reordered, or trimmed to part of their
    #: interval (at integer positions, trimming the child and parent intervals to
    #: corresponding positions), as long as node times are unchanged. Table algorithms
    #: that build new iedges from old ones in this way (e.g.
    #: :meth:`~giglib.Tables.trim_to_ancestry`) keep these flags.
    IEDGES_ORDER_INDEPENDENT = IEDGES_ALL & ~IEDGES_SORTED

    #: The requirements of algorithms that trace intervals up through the iedges on a
    #: set of tables, such as :meth:`~giglib.Tables.find_homology` and
    #: :meth:`~giglib.Tables.trim_to_ancestry`: parents older than children, valid
    #: intervals (non-negative, with the child interval increasing, and the same span as
    #: the parent interval), and the iedges for each child adjacent and ordered by
    #: chromosome (so that the iedges above a node can be found).
    IEDGES_FOR_TRACING = (
        IEDGES_PARENT_OLDER_THAN_CHILD
        | IEDGES_INTEGERS
        | IEDGES_INTERVALS
        | IEDGES_CHILD_INTERVAL_POSITIVE
        | IEDGES_FOR_CHILD_ADJACENT
        | IEDGES_FOR_CHILD_PRIMARY_ORDER_CHR_ASC
    )

    NONE = 0
