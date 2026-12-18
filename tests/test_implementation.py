"""
Tests of implementation details, rather than of the public API.

These tests check how the current (numpy-based) implementation stores tables and
maintains its internal indexes: for example preallocated storage sizes, the contents
of internal index structures, and internal attributes such as ``_data``. They are
expected to be rewritten or removed if the storage is reimplemented (e.g. in Rust).

All other test files should only use the public API, so that they can be used to
check any new implementation. See the "Internal storage" design note
(docs/design/storage.md, or https://hyanwong.github.io/giglib/design/storage.html).
"""

import numpy as np
import pytest

import giglib as gigl
from giglib.constants import ValidityFlags
from giglib.tables import _RowRanges
from tests.gigutil import random_tables, valid_tables_without_flags


class TestPreallocation:
    @pytest.mark.parametrize("cls", ["NodeTable", "IEdgeTable", "IndividualTable", "MutationTable"])
    def test_initial_sizes(self, cls):
        table = getattr(gigl.tables, cls)(initial_size=10)
        assert table._num_preallocated_rows == 10

    def test_from_tree_sequence_initial_sizes(self, simple_ts):
        tables = gigl.Tables.from_tree_sequence(simple_ts)
        assert tables.nodes._num_preallocated_rows == simple_ts.num_nodes
        assert tables.iedges._num_preallocated_rows == simple_ts.num_edges
        assert tables.individuals._num_preallocated_rows == simple_ts.num_individuals

    def test_initial_sizes_copy(self, simple_ts):
        tables = gigl.Tables.from_tree_sequence(simple_ts)
        copy = tables.copy()
        assert copy.nodes._num_preallocated_rows == simple_ts.num_nodes
        assert copy.iedges._num_preallocated_rows == simple_ts.num_edges
        assert copy.individuals._num_preallocated_rows == simple_ts.num_individuals


class TestFreezeData:
    @pytest.mark.parametrize(
        ("TableClass", "params"),
        [
            ("NodeTable", {"time": 0}),
            ("IndividualTable", {}),
            (
                "IEdgeTable",
                dict(child_left=0, child_right=1, parent_left=0, parent_right=1, child=0, parent=1),
            ),
        ],
    )
    def test_replace_data(self, TableClass, params):
        table = getattr(gigl.tables, TableClass)()
        table.add_row(**params)
        table.freeze()
        with pytest.raises((AttributeError, ValueError)):
            table._data = []
        unfrozen = table.copy()
        unfrozen._data = []
        assert len(unfrozen) == 0
        unfrozen.add_row(**params)
        assert len(unfrozen) == 1


class TestFrozenStorage:
    def test_data_not_writeable(self, simple_ts):
        # _data is a view created before freezing, so needs its own flag unsetting
        gig = gigl.Graph.from_tree_sequence(simple_ts)
        for name in gig.tables.table_classes._fields:
            table = getattr(gig.tables, name)
            assert not table._datastore.flags.writeable
            assert not table._data.flags.writeable


def spans(nodes):
    """The first row of each node and one more than its last, recomputed from the rows"""
    result = {}
    for i, node in enumerate(nodes.tolist()):
        first = result.get(node, (i, i))[0]
        result[node] = (first, i + 1)
    return result


def assert_index_matches_rows(iedges, num_nodes):
    expected = spans(iedges.child)
    for u in range(num_nodes + 2):  # (including nodes beyond any child)
        assert iedges._child_rows.span(u) == expected.get(u, (0, 0))


def assert_mutation_index_matches_rows(mutations, num_nodes):
    expected = spans(mutations.node)
    for u in range(num_nodes + 2):  # (including nodes beyond any with mutations)
        assert mutations._node_rows.span(u) == expected.get(u, (0, 0))


class TestRowRanges:
    # The index of rows by node, shared by the iedges (by child) and the mutations
    def test_empty(self):
        ranges = _RowRanges()
        assert ranges.span(0) == (0, 0)
        assert ranges.span(-1) == (0, 0)
        assert ranges.num_nodes() == 0

    def test_add_and_add_block_agree(self):
        nodes = np.array([4, 0, 4, 2, 0, 0, 7])
        chromosomes = np.array([0, 0, 0, 1, 1, 1, 0])
        one_at_a_time = _RowRanges()
        for row, (node, chromosome) in enumerate(zip(nodes.tolist(), chromosomes.tolist())):
            one_at_a_time.add(node, row, chromosome)
        in_blocks = _RowRanges()
        in_blocks.add_block(nodes[:3], 0, chromosomes[:3])
        in_blocks.add_block(nodes[3:], 3, chromosomes[3:])
        assert one_at_a_time == in_blocks
        for u in range(9):
            assert in_blocks.span(u) == spans(nodes).get(u, (0, 0))

    def test_rows_continue_across_blocks(self):
        ranges = _RowRanges()
        ranges.add_block(np.array([3, 3]), 0, np.array([0, 0]))
        ranges.add_block(np.array([3, 3]), 2, np.array([0, 1]))
        assert ranges.range(3, 0) == (0, 3)
        assert ranges.range(3, 1) == (3, 4)

    def test_numpy_chromosome(self):
        ranges = _RowRanges()
        ranges.add_block(np.arange(32769), 0, np.zeros(32769, dtype=np.int16))
        assert ranges.range(32768, np.int16(0)) == (32768, 32769)

    def test_new_chromosome_widens(self):
        ranges = _RowRanges()
        ranges.add(0, 0, 0)
        ranges.add(1, 1, 3)
        assert ranges.chromosome_end.shape[1] == 4
        assert ranges.range(0, 0) == (0, 1)
        assert ranges.range(1, 3) == (1, 2)
        assert ranges.range(1, 4) == (0, 0)

    @pytest.mark.parametrize("chromosome", [-1, np.int16(-1)])
    def test_negative_chromosome(self, chromosome):
        ranges = _RowRanges()
        with pytest.raises(ValueError, match="Chromosome IDs must be non-negative"):
            ranges.add(0, 0, chromosome)
        with pytest.raises(ValueError, match="Chromosome IDs must be non-negative"):
            ranges.add_block(np.array([0]), 0, np.array([chromosome]))
        assert ranges.num_nodes() == 0
        assert ranges.range(0, -1) == (0, 0)

    def test_equality_ignores_spare_capacity(self):
        ranges = _RowRanges()
        ranges.add(2, 0, 0)
        copy = ranges.copy()
        copy._grow(1000, 5)
        assert copy == ranges
        copy.add(5, 1, 0)
        assert copy != ranges

    def test_renumbered(self):
        ranges = _RowRanges()
        for row, (node, chromosome) in enumerate([(3, 0), (3, 1), (1, 0)]):
            ranges.add(node, row, chromosome)
        renumbered = ranges.renumbered(np.array([1, 3]))  # node 1 becomes 0, node 3 becomes 1
        assert renumbered.span(0) == (2, 3)
        assert renumbered.span(1) == (0, 2)
        assert renumbered.range(1, 1) == (1, 2)
        assert renumbered.chromosomes(1) == (0, 1)

    def test_range_on_chromosome(self):
        # Node 1 has rows on chromosomes 0, 2 and 5, node 3 on 0, 1 and 2, and node 0 on 9
        nodes = np.array([1, 1, 1, 1, 1, 3, 3, 3, 0])
        chromosomes = np.array([0, 0, 2, 5, 5, 0, 1, 2, 9])
        ranges = _RowRanges()
        ranges.add_block(nodes, 0, chromosomes)
        assert ranges.range(1, 0) == (0, 2)
        assert ranges.range(1, 2) == (2, 3)
        assert ranges.range(1, 5) == (3, 5)
        assert ranges.range(1, 3) == (0, 0)
        assert ranges.range(1, 9) == (0, 0)
        assert [ranges.range(3, c) for c in range(4)] == [(5, 6), (6, 7), (7, 8), (0, 0)]
        assert ranges.range(0, 9) == (8, 9)
        assert ranges.range(0, 0) == (0, 0)
        assert ranges.range(2, 0) == (0, 0)
        assert ranges.chromosomes(1) == (0, 2, 5)
        assert ranges.chromosomes(3) == (0, 1, 2)
        assert ranges.chromosomes(2) == ()

    @pytest.mark.parametrize("seed", range(5))
    def test_range_as_a_search(self, seed):
        # Random nodes, each with adjacent rows on random chromosomes: each range is what
        # a search of the chromosome column would give
        rng = np.random.default_rng(seed)
        nodes, chromosomes = [], []
        for u in rng.permutation(20).tolist():
            for c in rng.choice(6, rng.integers(0, 5), replace=False).tolist():
                n = int(rng.integers(1, 4))
                nodes += [u] * n
                chromosomes += [c] * n
        nodes, chromosomes = np.array(nodes, dtype=np.int64), np.array(chromosomes, dtype=np.int64)
        ranges = _RowRanges()
        ranges.add_block(nodes, 0, chromosomes)
        for u in range(21):
            for c in range(7):
                rows = np.flatnonzero((nodes == u) & (chromosomes == c))
                expected = (int(rows[0]), int(rows[-1]) + 1) if len(rows) else (0, 0)
                assert ranges.range(u, c) == expected
            assert ranges.chromosomes(u) == tuple(sorted(set(chromosomes[nodes == u].tolist())))


class TestIEdgeIndex:
    def test_index_used_in_equality(self, trivial_gig):
        tables = trivial_gig.tables
        sample = trivial_gig.tables.sample_nodes()[0]
        tables_copy = tables.copy()
        assert tables_copy.iedges == tables.iedges
        # Warning: this is a hack to test the index, and will invalidate it
        tables_copy.iedges._child_rows.start[sample] += 1
        assert tables_copy.iedges != tables.iedges
        tables_copy.iedges._child_rows.start[sample] -= 1  # Restore
        assert tables_copy.iedges == tables.iedges

    def test_equality_ignores_spare_capacity(self, trivial_gig):
        tables = trivial_gig.tables.copy()
        tables.iedges._child_rows._grow(1000, 5)
        assert tables.iedges == trivial_gig.tables.iedges

    def test_no_entry_for_childless_node(self):
        tables = gigl.Tables()
        tables.nodes.add_row(time=0)
        assert len(tables.iedges.ids_for_child(0)) == 0
        assert tables.iedges._child_rows.span(0) == (0, 0)
        assert tables.iedges._child_rows.span(-1) == (0, 0)

    def test_cleared(self, trivial_gig):
        tables = trivial_gig.tables.copy()
        tables.iedges.add_row(0, 4, child_left=10, child_right=20)
        assert tables.iedges._child_rows.num_nodes() > 0
        tables.iedges.clear()
        assert tables.iedges._child_rows.num_nodes() == 0

    def test_rows_not_adjacent(self):
        # The index records the span from a child's first row to its last
        tables = gigl.Tables()
        for child in (0, 1, 0, 2):
            tables.iedges.add_row(child, 3, child_right=1)
        assert tables.iedges._child_rows.span(0) == (0, 3)
        assert tables.iedges._child_rows.span(1) == (1, 2)
        assert tables.iedges._child_rows.span(2) == (3, 4)

    @pytest.mark.parametrize("seed", range(5))
    def test_matches_rows(self, seed):
        # Kept up to date as rows are added one at a time (add_row) or in blocks
        # (copying, sorting, simplifying), matching the index recomputed from the rows
        tables = random_tables(seed, recombination=0.5)
        assert_index_matches_rows(tables.iedges, len(tables.nodes))
        copy = tables.copy()
        assert_index_matches_rows(copy.iedges, len(copy.nodes))
        tables.sort()
        assert_index_matches_rows(tables.iedges, len(tables.nodes))
        tables.simplify()
        assert_index_matches_rows(tables.iedges, len(tables.nodes))

    @pytest.mark.parametrize("seed", range(5))
    def test_matches_rows_after_removing_nodes(self, seed):
        tables = random_tables(seed, recombination=0.5)
        tables.sort()
        tables.remove_non_ancestral_nodes()
        assert_index_matches_rows(tables.iedges, len(tables.nodes))

    def test_rows_appended_in_a_block(self):
        tables = gigl.Tables()
        tables.iedges.add_row(1, 3, child_right=1)
        block = tables.iedges._data[:0].copy()
        rows = np.zeros(3, dtype=block.dtype)
        rows["child"] = [2, 1, 2]
        rows["parent"] = 3
        rows["child_right"] = rows["parent_right"] = 1
        tables.iedges._append_rows(rows)
        assert_index_matches_rows(tables.iedges, 4)

    def test_negative_child_in_a_block(self):
        # The error leaves the table and its index unchanged
        tables = gigl.Tables()
        tables.iedges.add_row(0, 1, child_left=0, child_right=1, parent_left=0, parent_right=1)
        rows = np.zeros(2, dtype=tables.iedges._data.dtype)
        rows["child"] = [1, -1]
        with pytest.raises(ValueError, match="child IDs must be non-negative"):
            tables.iedges._append_rows(rows)
        assert len(tables.iedges) == 1
        assert not tables.iedges.edges_exist_for_child(1)
        assert_index_matches_rows(tables.iedges, 2)

    def test_range_for_chromosome(self):
        # A child's rows on each chromosome, found from the chromosome column (with no
        # search if all its rows are on one chromosome)
        tables = gigl.Tables()
        for chromosome in (0, 0, 2, 5, 5, 5):
            tables.iedges.add_row(0, 1, child_right=1, child_chromosome=chromosome, parent_chromosome=chromosome)
        tables.iedges.add_row(2, 1, child_right=1, child_chromosome=3, parent_chromosome=3)
        iedges = tables.iedges
        assert iedges._range_for_child(0, 0) == (0, 2)
        assert iedges._range_for_child(0, 2) == (2, 3)
        assert iedges._range_for_child(0, 5) == (3, 6)
        assert iedges._range_for_child(0, 1) == (0, 0)
        assert iedges._range_for_child(0, 7) == (0, 0)
        assert iedges._range_for_child(2, 3) == (6, 7)
        assert iedges._range_for_child(2, 0) == (0, 0)
        assert iedges._range_for_child(1, 0) == (0, 0)


class TestMutationIndex:
    @pytest.mark.parametrize("seed", range(5))
    def test_matches_rows(self, seed):
        # Kept up to date as rows are added one at a time (add_row) or in blocks
        # (copying, sorting, simplifying, removing nodes)
        tables = random_tables(seed, recombination=0.5)
        assert len(tables.mutations) > 0
        assert_mutation_index_matches_rows(tables.mutations, len(tables.nodes))
        assert_mutation_index_matches_rows(tables.mutations.copy(), len(tables.nodes))
        tables.sort()
        assert_mutation_index_matches_rows(tables.mutations, len(tables.nodes))
        tables.simplify()
        assert_mutation_index_matches_rows(tables.mutations, len(tables.nodes))
        tables.remove_non_ancestral_nodes()
        assert_mutation_index_matches_rows(tables.mutations, len(tables.nodes))

    @pytest.mark.parametrize(
        ("rows", "in_order"),
        [
            ([(0, 0, 1), (0, 0, 1), (0, 1, 0), (2, 0, 5), (1, 0, 0)], True),
            ([(0, 0, 2), (0, 0, 1)], False),  # positions decrease
            ([(0, 1, 0), (0, 0, 5)], False),  # chromosomes decrease
            ([(0, 0, 1), (1, 0, 1), (0, 0, 2)], False),  # node 0's rows aren't adjacent
        ],
    )
    def test_order_recorded(self, rows, in_order):
        # Whether the mutations are in order is the same, whether recorded as each row is
        # added, or for a block of rows, or for the rows split between two blocks
        one_at_a_time = gigl.Tables().mutations
        for node, chromosome, position in rows:
            one_at_a_time.add_row(node, position, "A", chromosome=chromosome)
        assert one_at_a_time._node_ranges_valid == in_order
        for split in range(len(rows) + 1):
            in_blocks = gigl.Tables().mutations
            in_blocks._append_rows(one_at_a_time._data[:split], one_at_a_time._extra_data[:split])
            in_blocks._append_rows(one_at_a_time._data[split:], one_at_a_time._extra_data[split:])
            assert in_blocks._node_ranges_valid == in_order
            assert in_blocks._node_rows == one_at_a_time._node_rows

    def test_negative_node(self):
        mutations = gigl.Tables().mutations
        with pytest.raises(ValueError, match="node IDs must be non-negative"):
            mutations.add_row(-1, 0, "A")
        assert len(mutations) == 0

    def test_negative_node_in_a_block(self):
        # The error leaves the table and its index unchanged
        mutations = gigl.Tables().mutations
        mutations.add_row(0, 0, "A")
        rows = np.zeros(2, dtype=mutations._data.dtype)
        rows["node"] = [1, -1]
        with pytest.raises(ValueError, match="node IDs must be non-negative"):
            mutations._append_rows(rows, [["A", None], ["A", None]])
        assert len(mutations) == 1
        assert_mutation_index_matches_rows(mutations, 2)

    def test_range_for_node(self):
        # The (start, end) ranges match ids_for_node(), without creating an array
        mutations = gigl.Tables().mutations
        for node, chrom, pos in [(3, 0, 1), (3, 0, 1), (3, 0, 4), (3, 2, 0), (1, 0, 7)]:
            mutations.add_row(node, pos, "A", chromosome=chrom)
        assert mutations._range_for_node(3) == (0, 4)
        assert mutations._range_for_node(3, chromosome=2) == (3, 4)
        assert mutations._range_for_node(0) == (0, 0)
        assert mutations._range_for_node(3, chromosome=1) == (0, 0)
        for node, chrom in [(3, None), (3, 2), (1, None), (0, None), (3, 1)]:
            start, end = mutations._range_for_node(node, chromosome=chrom)
            kwargs = {} if chrom is None else {"chromosome": chrom}
            assert list(range(start, end)) == list(mutations.ids_for_node(node, **kwargs))


class TestGraphParentIndex:
    def test_no_edges(self):
        tables = gigl.Tables()
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
        tables.nodes.add_row(1, flags=0)
        gig = tables.graph()
        # Cached values should be defined but empty
        assert gig._parent_rows.num_nodes() == 0
        assert gig._iedge_map_sorted_by_parent.shape == (0,)

    @pytest.mark.parametrize(
        "name",
        ["child", "parent", "child_left", "child_right", "parent_left", "parent_right"],
    )
    def test_parent_order_matches_tskit(self, simple_ts, name):
        # Iedges sorted by parent are in the same order as tskit edges
        gig = gigl.Graph.from_tree_sequence(simple_ts)
        suffix = name.split("_")[-1]
        ts_order = gig._iedge_map_sorted_by_parent
        assert np.all(getattr(gig.tables.iedges, name)[ts_order] == getattr(simple_ts, "edges_" + suffix))
        ie = gig.iedges[ts_order[0]]
        assert getattr(ie, name) == getattr(simple_ts.edge(0), suffix)


class TestIncrementalValidationChecks:
    """
    Which rows and flags Tables.validate() checks, as recorded by wrapping the private
    method that checks them: incremental validation only checks what it needs to
    """

    @staticmethod
    def record_checks(tables, monkeypatch):
        # Record the (flags, start) of each check of some iedges
        checks = []
        check = tables._check_iedges

        def recording_check(flags, start=0, stop=None):
            if flags and start < (len(tables.iedges) if stop is None else stop):
                checks.append((flags, start))
            check(flags, start, stop)

        monkeypatch.setattr(tables, "_check_iedges", recording_check)
        return checks

    def test_only_new_rows_are_checked(self, monkeypatch):
        tables = valid_tables_without_flags()
        tables.validate()
        checks = self.record_checks(tables, monkeypatch)
        tables.validate()
        assert checks == []  # nothing new to check
        n = len(tables.iedges)
        tables.nodes.add_row(0)  # adding nodes doesn't affect the existing iedges
        tables.iedges.add_row(4, 1, child_right=10)
        tables.validate()
        assert checks == [(ValidityFlags.IEDGES_ALL, n)]
        assert tables.iedges.validity_flags == ValidityFlags.IEDGES_ALL

    def test_newly_required_flags_checked_for_all_rows(self, monkeypatch):
        tables = valid_tables_without_flags()
        tables.validate(ValidityFlags.IEDGES_INTERVALS)
        checks = self.record_checks(tables, monkeypatch)
        tables.iedges.add_row(3, 1, child_left=10, child_right=12, child_chromosome=1)
        tables.validate(ValidityFlags.IEDGES_INTERVALS | ValidityFlags.IEDGES_INTEGERS)
        assert checks == [(ValidityFlags.IEDGES_INTEGERS, 0), (ValidityFlags.IEDGES_INTERVALS, len(tables.iedges) - 1)]

    def test_changed_nodes_rechecked_for_all_rows(self, monkeypatch):
        tables = valid_tables_without_flags()
        tables.validate()
        checks = self.record_checks(tables, monkeypatch)
        tables.change_times(1)
        tables.validate()
        assert checks == [(ValidityFlags.IEDGES_COMBO_NODE_TABLE, 0)]

    def test_copied_tables_keep_node_time_flags(self, monkeypatch):
        tables = valid_tables_without_flags()
        tables.validate()
        copy = tables.copy()
        checks = self.record_checks(copy, monkeypatch)
        copy.validate()
        assert checks == []  # nothing needs checking again


def tables_with_mutations():
    """
    Valid tables (see valid_tables_without_flags) with mutations above nodes 2, 1 and 0
    (the root), sorted and validated
    """
    tables = valid_tables_without_flags()
    tables.mutations.add_row(2, 1, "A", time=0.5)  # parent: node 1, at time 1
    tables.mutations.add_row(1, 5, "C", time=1.5)  # parent: node 0, at time 2
    tables.mutations.add_row(0, 3, "G", time=3)  # no parent
    tables.sort()
    tables.validate()
    return tables


class TestIncrementalMutationChecks:
    """
    Which rows and flags of the mutations Tables.validate() checks, as recorded by
    wrapping the private method that checks them
    """

    DEFINITIONAL = ValidityFlags.MUTATIONS_ALL & ~ValidityFlags.MUTATIONS_WITHIN_NODE_SORTED
    SORTED = ValidityFlags.MUTATIONS_WITHIN_NODE_SORTED  # (found from the index, so always checked)

    @staticmethod
    def record_checks(tables, monkeypatch):
        checks = []
        check = tables._check_mutations

        def recording_check(flags, start=0, stop=None):
            if flags and start < (len(tables.mutations) if stop is None else stop):
                checks.append((flags, start))
            check(flags, start, stop)

        monkeypatch.setattr(tables, "_check_mutations", recording_check)
        return checks

    def test_only_new_rows_are_checked(self, monkeypatch):
        tables = tables_with_mutations()
        checks = self.record_checks(tables, monkeypatch)
        tables.validate()
        assert checks == [(self.SORTED, 0)]
        n = len(tables.mutations)
        tables.mutations.add_row(3, 2, "T", chromosome=1, time=0.2)
        assert not tables.mutations.validity_flags & self.DEFINITIONAL  # until validated
        tables.validate()
        assert checks[1:] == [(self.SORTED, 0), (self.DEFINITIONAL, n)]
        assert tables.mutations.validity_flags == ValidityFlags.MUTATIONS_ALL

    def test_added_iedges_recheck_parent_times(self, monkeypatch):
        # Adding iedges can give a mutation a younger parent
        tables = tables_with_mutations()
        checks = self.record_checks(tables, monkeypatch)
        tables.nodes.add_row(4)  # older than the root's mutation (time 3)
        tables.iedges.add_row(0, 4, child_right=10)
        tables.sort()
        tables.validate()
        assert checks == [(self.SORTED, 0), (ValidityFlags.MUTATIONS_PARENT_TIMES, 0)]

    def test_changed_nodes_rechecked_for_all_rows(self, monkeypatch):
        tables = tables_with_mutations()
        checks = self.record_checks(tables, monkeypatch)
        tables.change_times(1)
        tables.validate()
        assert checks == [(self.SORTED, 0), (ValidityFlags.MUTATIONS_COMBO_NODE_TABLE, 0)]

    def test_copied_tables_keep_mutation_flags(self, monkeypatch):
        copy = tables_with_mutations().copy()
        checks = self.record_checks(copy, monkeypatch)
        copy.validate()
        assert checks == [(self.SORTED, 0)]  # nothing else needs checking again


class TestMutationValidity:
    def test_iedge_added_later_gives_a_younger_parent(self):
        # A mutation on a chromosome of node 3 with no parent, until an iedge is added
        # from a parent younger than the mutation
        tables = tables_with_mutations()
        tables.mutations.add_row(3, 2, "T", time=0.3)
        tables.validate()
        tables.nodes.add_row(0.2)
        tables.iedges.add_row(3, 4, child_right=10)
        tables.sort()
        with pytest.raises(ValueError, match="not younger than the parent"):
            tables.validate()

    def test_node_time_changed_under_a_mutation(self):
        # Node 0 becomes younger than the mutation above node 1 (but still older than node 1)
        tables = tables_with_mutations()
        tables.nodes[0] = tables.nodes[0]._replace(time=1.4)
        tables.mutations._data["time"][tables.mutations.node == 0] = 3  # (above the root)
        with pytest.raises(ValueError, match="not younger than the parent"):
            tables.validate()

    def test_time_order_when_not_sorted_checks_new_rows(self):
        # Unsorted mutations (node 2, then node 1, then node 2 again): each new row is
        # checked against the earlier rows of its own stack, wherever they are in the table
        tables = valid_tables_without_flags()
        tables.mutations.add_row(2, 3, "A", time=0.2)
        tables.mutations.add_row(1, 5, "C", time=1.5)
        tables.validate(ValidityFlags.MUTATIONS_TIME_ORDERED)
        tables.mutations.add_row(2, 4, "G", time=0.1)  # a new stack, at node 2
        tables.mutations.add_row(1, 5, "T", time=1.2)  # after C (1.5), in C's stack: in order
        tables.validate(ValidityFlags.MUTATIONS_TIME_ORDERED)
        tables.mutations.add_row(1, 5, "A", time=1.4)  # after T (1.2), in the same stack: out of order
        with pytest.raises(ValueError, match="must be in time order"):
            tables.validate(ValidityFlags.MUTATIONS_TIME_ORDERED)

    def test_time_order_when_not_sorted(self):
        # The mutations at node 2, position 3 aren't adjacent, but are still out of order
        tables = valid_tables_without_flags()
        tables.mutations.add_row(2, 3, "A", time=0.2)
        tables.mutations.add_row(1, 5, "C", time=1.5)
        tables.mutations.add_row(2, 3, "G", time=0.7)
        with pytest.raises(ValueError, match="must be in time order"):
            tables.validate(ValidityFlags.MUTATIONS_TIME_ORDERED)


class TestClosestHomologuesStopsEarly:
    def test_stops_once_all_positions_have_homology(self, monkeypatch):
        # u and v (nodes 0 and 1) are children of A (node 2), which has a chain of 50
        # older ancestors above it. All the positions of u and v find their closest
        # homology at A, so tracing should stop there, rather than continue up the chain
        tables = gigl.Tables()
        tables.nodes.add_row(0)
        tables.nodes.add_row(0)
        for time in range(1, 52):
            tables.nodes.add_row(time)
        for child in range(52):
            parent = 2 if child < 2 else child + 1
            tables.iedges.add_row(child, parent, child_right=10)
        tables.sort()
        tables.validate()

        # Record the nodes whose iedges are looked up as tracing goes up through them
        looked_up = []
        ids_for_child = tables.iedges.ids_for_child

        def recording_ids_for_child(node, *args, **kwargs):
            looked_up.append(node)
            return ids_for_child(node, *args, **kwargs)

        monkeypatch.setattr(tables.iedges, "ids_for_child", recording_ids_for_child)
        tables.find_homology(0, 1, mode="closest_homologues")
        assert set(looked_up) <= {0, 1, 2}
        looked_up.clear()
        tables.find_homology(0, 1, mode="all")
        assert len(set(looked_up)) > 50  # "all" carries on to the root
