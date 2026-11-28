"""
Tests for Tables.simplify (and Graph.simplify): simplification keeps the samples and the
branch points of the position tree, so the ancestry of the samples is unchanged (see the
simplification design note)
"""

import itertools

import msprime
import numpy as np
import pytest
import tskit

import giglib as gigl
from giglib.tools.simulation.microsatellites_forward import DTWF_microsatellite_sim
from giglib.tools.simulation.one_break_inversions import DTWF_one_break_no_rec_inversions_slow_sim
from giglib.tools.simulation.single_origin import sim_single_origin
from tests.gigutil import homologous_positions, random_tables


def check_homology_unchanged(tables, simplified, node_map, samples, mode):
    """
    find_homology gives the same results before and after simplifying, for each pair of
    the first four samples, once the nodes are relabelled
    """
    for u, v in itertools.combinations(samples[:4], 2):
        before = {
            (x, y, int(node_map[mrca]), z)
            for x, y, mrca, z in homologous_positions(tables.find_homology(u, v, mode=mode))
        }
        after = homologous_positions(simplified.find_homology(int(node_map[u]), int(node_map[v]), mode=mode))
        assert after == before


def length_from_ancestry(tables, u, chromosome):
    """
    The length of a chromosome of u as known from u's own ancestry: from the iedges above
    u and the mutations above it, but not from the iedges to its children
    """
    ends = [tables.iedges[i].child_right for i in tables.iedges.ids_for_child(u, chromosome=chromosome)]
    for i in tables.mutations.ids_for_node(u):
        if tables.mutations[i].chromosome == chromosome:
            ends.append(tables.mutations[i].position + 1)
    return max(ends, default=0)


def check_invariants(gig, samples):
    """
    The invariants of simplify() (see its docstring), for these samples of a GIG
    """
    tables = gig.tables.copy()
    node_map = tables.simplify(samples)
    simplified = tables.graph()
    for u in samples:
        for chromosome in gig.chromosomes(u):
            before = gig.haplotype(u, chromosome=chromosome)
            after = simplified.haplotype(int(node_map[u]), chromosome=chromosome)
            # The genome is known at least as far as its own ancestry shows. Beyond that, it
            # can be shorter, if it was only known from children that are removed (a GIG
            # has no record of genome lengths, #158), but that is all missing data
            assert len(after) >= length_from_ancestry(gig.tables, u, chromosome)
            assert before == after + "N" * (len(before) - len(after))
    for mode in ["first_mrca", "closest_homologues", "all"]:
        check_homology_unchanged(gig.tables, tables, node_map, samples, mode)
    again = tables.copy()
    again.simplify()
    assert again == tables


def some_nodes(gig, seed):
    """
    Up to six nodes of a GIG, chosen at random: samples of mixed times, some of them
    ancestors of others or roots
    """
    rng = np.random.default_rng(seed)
    return [int(u) for u in rng.choice(len(gig.nodes), size=min(6, len(gig.nodes)), replace=False)]


class TestInvariants:
    """
    The invariants of simplify(), on the hand-built examples and the simulators, using the
    samples and also nodes of mixed times as samples
    """

    @pytest.mark.parametrize(
        "name",
        [
            "trivial_gig",
            "extended_inversion_gig",
            "double_inversion_gig",
            "multi_chromosome_gig",
            "all_sv_types_no_re_gig",
            "all_sv_types_1re_gig",
            "all_sv_types_2re_gig",
            "inverted_duplicate_gig",
            "inverted_duplicate_with_missing_gig",
            "unequal_crossover_gig",
        ],
    )
    def test_examples(self, name, request):
        gig = request.getfixturevalue(name)
        check_invariants(gig, [int(u) for u in gig.sample_nodes().ids])
        for seed in range(3):
            check_invariants(gig, some_nodes(gig, seed))

    @pytest.mark.parametrize("seed", range(5))
    @pytest.mark.parametrize("recombination", [0, 0.3])
    def test_random_tables(self, seed, recombination):
        gig = random_tables(seed, recombination=recombination).graph()
        check_invariants(gig, [int(u) for u in gig.sample_nodes().ids])
        check_invariants(gig, some_nodes(gig, seed))

    @pytest.mark.parametrize("seed", range(1, 6))
    def test_microsatellites(self, seed):
        loci = ((20, 2, 5), (70, 3, 4), (120, 2, 6))
        sim = DTWF_microsatellite_sim(loci, mutation_rate=0.2, min_chain_length=100, max_gap=20)
        gig = sim.run(num_diploids=5, seq_lens=[200], gens=8, random_seed=seed)
        check_invariants(gig, [int(u) for u in gig.sample_nodes(time=0).ids])
        check_invariants(gig, some_nodes(gig, seed))

    @pytest.mark.parametrize("seed", range(1, 4))
    def test_inversions_two_chromosomes(self, seed):
        gig = DTWF_one_break_no_rec_inversions_slow_sim().run(
            num_diploids=6, seq_lens=[100, 50], gens=10, random_seed=seed
        )
        check_invariants(gig, [int(u) for u in gig.sample_nodes(time=0).ids])
        check_invariants(gig, some_nodes(gig, seed))

    @pytest.mark.parametrize("seed", range(1, 4))
    def test_single_origin(self, seed):
        gig = sim_single_origin(6, 40, duplication_rate=0.1, deletion_rate=0.03, mean_length=5, random_seed=seed)
        check_invariants(gig, [int(u) for u in gig.sample_nodes().ids])
        check_invariants(gig, some_nodes(gig, seed))

    def test_length_known_only_from_removed_children(self):
        # A sample with no mutations, known to have 10 positions only from its child,
        # which is removed: its genome is known only as far as the other child shows
        tables = gigl.Tables()
        tables.nodes.add_row(1, flags=gigl.NODE_IS_SAMPLE)  # 0: the sample
        tables.nodes.add_row(0)  # 1: removed
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)  # 2: another sample
        tables.iedges.add_row(1, 0, child_left=0, child_right=10, parent_left=0, parent_right=10)
        tables.iedges.add_row(2, 0, child_left=0, child_right=6, parent_left=0, parent_right=6)
        tables.sort()
        tables.validate()
        assert tables.copy().graph().sequence_length(0) == 10
        tables.simplify()
        assert tables.graph().sequence_length(0) == 6


class TestWithoutStructuralVariants:
    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_same_as_tskit(self, seed):
        # 50 samples, simplified to 20 of them, keeping unary nodes: simplifying the GIG
        # gives the same as tskit's simplify (without keeping unary nodes)
        ts = msprime.sim_ancestry(25, sequence_length=1000, recombination_rate=1e-3, random_seed=seed)
        ts = msprime.sim_mutations(ts, rate=1e-3, random_seed=seed)
        subset = np.arange(20)
        ts = ts.simplify(subset, keep_unary=True)
        gig = gigl.Graph.from_tree_sequence(ts)
        simplified = gig.simplify()
        assert len(simplified.nodes) < len(gig.nodes)
        ours = simplified.to_tree_sequence().dump_tables()
        expected = ts.simplify(keep_input_roots=True).dump_tables()
        assert ours.nodes.time.tolist() == expected.nodes.time.tolist()
        assert ours.nodes.flags.tolist() == expected.nodes.flags.tolist()
        ours.edges.squash()
        expected.edges.squash()
        assert ours.edges == expected.edges
        for u in subset:
            assert simplified.haplotype(u) == gig.haplotype(u)

    def test_forward_simulation(self):
        # A forward simulation, without structural variants, also has many unary nodes. It
        # has not fully coalesced, so the roots of lineages are kept (as with tskit's
        # keep_input_roots), but numbered in a different order: compare the edges using
        # the original node IDs
        gig = DTWF_one_break_no_rec_inversions_slow_sim().run(num_diploids=10, seq_lens=[200], gens=10, random_seed=1)
        samples = gig.sample_nodes(time=0).ids
        tables = gig.tables.copy()
        node_map = tables.simplify(samples)
        ts, ts_node_map = gig.to_tree_sequence().simplify(
            samples, filter_individuals=False, keep_input_roots=True, map_nodes=True
        )
        ours = tables.graph().to_tree_sequence().dump_tables()
        expected = ts.dump_tables()
        ours.edges.squash()
        expected.edges.squash()
        ours_original = {new: old for old, new in enumerate(node_map) if new != gigl.NULL}
        expected_original = {new: old for old, new in enumerate(ts_node_map) if new != tskit.NULL}
        assert {(e.left, e.right, ours_original[e.parent], ours_original[e.child]) for e in ours.edges} == {
            (e.left, e.right, expected_original[e.parent], expected_original[e.child]) for e in expected.edges
        }

    def test_already_simplified(self):
        # msprime's tree sequences are already simplified, so nothing is removed
        ts = msprime.sim_ancestry(5, sequence_length=100, recombination_rate=0.01, random_seed=1)
        ts = msprime.sim_mutations(ts, rate=0.02, random_seed=1)
        gig = gigl.Graph.from_tree_sequence(ts)
        simplified = gig.simplify()
        assert len(simplified.nodes) == len(gig.nodes)
        assert len(simplified.iedges) == len(gig.iedges)
        for u in gig.sample_nodes().ids:
            assert simplified.haplotype(u) == gig.haplotype(u)


class TestWithRearrangements:
    @pytest.mark.parametrize("seed", range(10))
    @pytest.mark.parametrize("recombination", [0, 0.3])
    def test_haplotypes_unchanged(self, seed, recombination):
        tables = random_tables(seed, recombination=recombination)
        samples = [int(u) for u in tables.sample_nodes()]
        gig = tables.copy().graph()
        simplified = tables.copy()
        node_map = simplified.simplify(samples)
        simplified = simplified.graph()
        assert len(simplified.nodes) < len(gig.nodes)
        for u in samples:
            assert simplified.haplotype(int(node_map[u])) == gig.haplotype(u)

    @pytest.mark.parametrize("seed", range(10))
    @pytest.mark.parametrize("recombination", [0, 0.3])
    @pytest.mark.parametrize("mode", ["first_mrca", "closest_homologues", "all"])
    def test_homology_unchanged(self, seed, recombination, mode):
        tables = random_tables(seed, recombination=recombination)
        samples = [int(u) for u in tables.sample_nodes()]
        simplified = tables.copy()
        node_map = simplified.simplify(samples)
        check_homology_unchanged(tables, simplified, node_map, samples, mode)

    @pytest.mark.parametrize("seed", range(10))
    @pytest.mark.parametrize("recombination", [0, 0.3])
    @pytest.mark.parametrize("mode", ["first_mrca", "closest_homologues", "all"])
    def test_homology_with_itself_unchanged(self, seed, recombination, mode):
        # The paralogous homology of a genome with itself is unchanged too
        tables = random_tables(seed, recombination=recombination)
        samples = [int(u) for u in tables.sample_nodes()]
        simplified = tables.copy()
        node_map = simplified.simplify(samples)
        for u in samples[:3]:
            before = {
                (x, y, int(node_map[mrca]), z)
                for x, y, mrca, z in homologous_positions(tables.find_homology(u, u, mode=mode))
            }
            after = homologous_positions(simplified.find_homology(int(node_map[u]), int(node_map[u]), mode=mode))
            assert after == before

    @pytest.mark.parametrize("mode", ["first_mrca", "closest_homologues", "all"])
    def test_single_origin(self, mode):
        # Genomes grown from a single base pair: everything is homologous, through copies
        gig = sim_single_origin(10, 150, duplication_rate=0.1, deletion_rate=0.03, mean_length=5, random_seed=1)
        samples = [int(u) for u in gig.sample_nodes().ids]
        tables = gig.tables.copy()
        simplified = gig.tables.copy()
        node_map = simplified.simplify(samples)
        assert len(simplified.nodes) < len(tables.nodes) / 10
        check_homology_unchanged(tables, simplified, node_map, samples, mode)


class TestSimplify:
    def test_twice_is_the_same_as_once(self):
        tables = random_tables(1)
        tables.simplify()
        once = tables.copy()
        node_map = tables.simplify()
        assert list(node_map) == list(range(len(once.nodes)))
        assert tables == once

    def test_samples_first_in_order(self):
        tables = random_tables(1)
        samples = [int(u) for u in tables.sample_nodes()][::-1]
        node_map = tables.simplify(samples)
        assert [int(node_map[u]) for u in samples] == list(range(len(samples)))
        assert list(tables.sample_nodes()) == list(range(len(samples)))

    @pytest.mark.parametrize(
        ("parent_left", "parent_right", "expected"),
        [
            (3, 10, (2, "T")),  # X has A's 3-10: A's position 5 is X's 2
            (10, 0, (4, "A")),  # X has A's 0-10 inverted: A's 5 is X's 4, and T becomes A
        ],
    )
    def test_mutation_moved_to_its_position_below(self, parent_left, parent_right, expected):
        # A (node 1) has a mutation T at its position 5, and is bypassed, so the mutation
        # moves down to the sample X (node 2), at the position that A's 5 maps to in X
        tables = gigl.Tables()
        tables.nodes.add_row(2)  # 0: R
        tables.nodes.add_row(1)  # 1: A
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)  # 2: X
        tables.iedges.add_row(1, 0, child_right=10)
        length = abs(parent_right - parent_left)
        tables.iedges.add_row(2, 1, child_right=length, parent_left=parent_left, parent_right=parent_right)
        tables.mutations.add_row(1, 5, "T")
        tables.sort()
        tables.validate()
        node_map = tables.simplify()
        assert node_map[1] == gigl.NULL
        assert [(m.node, m.position, m.derived_state) for m in tables.mutations] == [(0, *expected)]

    def test_metadata_kept(self):
        # A (node 1) is bypassed, so its mutation moves down to the sample X, keeping its
        # metadata, and the kept nodes R and X keep theirs
        tables = gigl.Tables()
        tables.nodes.add_row(2, metadata="R")  # 0: R
        tables.nodes.add_row(1, metadata="A")  # 1: A
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE, metadata="X")  # 2: X
        tables.iedges.add_row(1, 0, child_right=10)
        tables.iedges.add_row(2, 1, child_right=10)
        tables.mutations.add_row(1, 5, "T", metadata="on A")
        tables.mutations.add_row(2, 6, "G", metadata="on X")
        tables.sort()
        tables.validate()
        node_map = tables.simplify()
        assert list(node_map) == [1, gigl.NULL, 0]
        assert [node.metadata for node in tables.nodes] == ["X", "R"]
        assert [(m.node, m.position, m.metadata) for m in tables.mutations] == [(0, 5, "on A"), (0, 6, "on X")]

    def test_tandem_duplication_keeps_the_parent(self):
        # The copies of a tandem duplication merge in the parent, which is kept, but the
        # duplicated genome (if not a sample) is bypassed
        tables = gigl.Tables()
        tables.nodes.add_row(2)  # 0: the parent
        tables.nodes.add_row(1)  # 1: with a tandem duplication of the parent's 0-10
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)  # 2: a sample, inheriting 1
        tables.iedges.add_row(1, 0, child_left=0, child_right=10, parent_left=0, parent_right=10)
        tables.iedges.add_row(1, 0, child_left=10, child_right=20, parent_left=0, parent_right=10)
        tables.iedges.add_row(2, 1, child_right=20)
        tables.sort()
        tables.validate()
        node_map = tables.simplify()
        assert list(node_map) == [1, gigl.NULL, 0]
        assert [
            (ie.child, ie.parent, ie.child_left, ie.child_right, ie.parent_left, ie.parent_right)
            for ie in tables.iedges
        ] == [
            (0, 1, 0, 10, 0, 10),
            (0, 1, 10, 20, 0, 10),
        ]

    def test_graph(self):
        tables = random_tables(2)
        gig = tables.graph()
        samples = gig.sample_nodes()
        simplified = gig.simplify(samples)  # Node objects are accepted
        for i, u in enumerate(samples):
            assert simplified.haplotype(i) == gig.haplotype(u)

    def test_distinct_samples(self):
        tables = random_tables(1)
        with pytest.raises(ValueError, match="distinct"):
            tables.simplify([20, 20])

    @pytest.mark.parametrize("sample", [-1, 1000])
    def test_samples_are_nodes(self, sample):
        tables = random_tables(1)
        with pytest.raises(ValueError, match="not a node ID"):
            tables.simplify([sample])

    @pytest.mark.parametrize("positions", [[], [0, 1, 2, 3, 4]])
    def test_missing_data_at_the_end_is_kept(self, positions):
        # A sample inherits 0-10 from a root with mutations at these positions only, so
        # the rest is missing data. The root is kept, as otherwise the sample's genome
        # would only be known up to its last mutation
        tables = gigl.Tables()
        tables.nodes.add_row(1)  # 0: the root
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)  # 1: the sample
        tables.iedges.add_row(1, 0, child_left=0, child_right=10, parent_left=0, parent_right=10)
        for x in positions:
            tables.mutations.add_row(0, x, "A")
        tables.sort()
        tables.validate()
        haplotype = tables.copy().graph().haplotype(1)
        tables.simplify()
        gig = tables.graph()
        assert gig.sequence_length(0) == 10
        assert gig.haplotype(0) == haplotype


def lineage(tables, u, x):
    """
    The lineage of position x of node u: a list of (node, position, the node it came from),
    from u up to a root
    """
    result = [(u, x, None)]
    while True:
        node, position, _ = result[-1]
        iedges = [tables.iedges[i] for i in tables.iedges.ids_for_child(node)]
        above = [ie for ie in iedges if ie.child_left <= position < ie.child_right]
        if not above:
            return result
        (ie,) = above
        result.append((ie.parent, gigl.PositionMap.from_iedge(ie).position(position), node))


class TestDuplicationNodesRule:
    """
    The rule of the homology index (see its design note): keep only the samples, the
    duplication nodes (in their duplicated regions) and the ends of lineages, bypassing all
    other branch points, so each genome maps to its nearest duplication node or lineage end
    """

    @staticmethod
    def duplication_below_a_split():
        # R (a root) -> P -> D, which has a tandem duplication of P's 0-10 (its 0-10 and 10-20
        # both inherit P's 0-10), and two samples A and B inheriting all of D, so D is also a
        # split
        tables = gigl.Tables()
        tables.nodes.add_row(3)  # 0: R
        tables.nodes.add_row(2)  # 1: P
        tables.nodes.add_row(1)  # 2: D
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)  # 3: A
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)  # 4: B
        tables.iedges.add_row(1, 0, child_right=10)
        tables.iedges.add_row(2, 1, child_left=0, child_right=10, parent_left=0, parent_right=10)
        tables.iedges.add_row(2, 1, child_left=10, child_right=20, parent_left=0, parent_right=10)
        tables.iedges.add_row(3, 2, child_right=20)
        tables.iedges.add_row(4, 2, child_right=20)
        tables.sort()
        tables.validate()
        return tables

    def test_keeps_the_duplication_node_but_not_where_the_copies_merge(self):
        # simplify() keeps R (the end of the lineages), P (where the copies merge) and D (a
        # split); the index's rule bypasses P, and D's copies both map to R's 0-10
        tables = self.duplication_below_a_split()
        node_map = tables._simplify([3, 4], keep="duplication_nodes")
        assert list(node_map) == [3, gigl.NULL, 2, 0, 1]
        assert [
            (ie.child, ie.parent, ie.child_left, ie.child_right, ie.parent_left, ie.parent_right)
            for ie in tables.iedges
        ] == [
            (2, 3, 0, 10, 0, 10),
            (2, 3, 10, 20, 0, 10),
            (0, 2, 0, 20, 0, 20),
            (1, 2, 0, 20, 0, 20),
        ]

    def test_bypasses_a_split(self):
        # Two samples inherit all of S, which inherits all of a root R: S is bypassed
        tables = gigl.Tables()
        tables.nodes.add_row(2)  # 0: R
        tables.nodes.add_row(1)  # 1: S
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)  # 2
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)  # 3
        tables.iedges.add_row(1, 0, child_right=10)
        tables.iedges.add_row(2, 1, child_right=10)
        tables.iedges.add_row(3, 1, child_right=10)
        tables.sort()
        tables.validate()
        node_map = tables._simplify([2, 3], keep="duplication_nodes")
        assert list(node_map) == [2, gigl.NULL, 0, 1]

    @pytest.mark.parametrize("seed", range(5))
    def test_same_homology(self, seed):
        # The homologous pairs of positions (ignoring MRCAs) are those of the full tables
        tables = random_tables(seed, recombination=0.3)
        samples = [int(u) for u in tables.sample_nodes()][:5]
        reduced = tables.copy()
        node_map = reduced._simplify(samples, keep="duplication_nodes")
        for u, v in itertools.combinations_with_replacement(samples, 2):
            full = {(x, y) for x, y, _, _ in homologous_positions(tables.find_homology(u, v, mode="all"))}
            table = reduced.find_homology(int(node_map[u]), int(node_map[v]), mode="all")
            assert {(x, y) for x, y, _, _ in homologous_positions(table)} == full

    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_same_copies(self, seed):
        # Without recombination, two positions are the same copy if their lineages, in the full
        # tables, meet arriving from different nodes (a split), and different copies if from
        # the same node (through two of its iedges). With the index's rule, they are the same
        # copy if they are at the same position of the first node on both their lineages.
        tables = sim_single_origin(
            10, 80, duplication_rate=0.1, deletion_rate=0.05, mean_length=3, random_seed=seed
        ).dump_tables()
        samples = [int(u) for u in tables.sample_nodes()][:4]
        reduced = tables.copy()
        node_map = reduced._simplify(samples, keep="duplication_nodes")
        for u, v in itertools.combinations(samples, 2):
            for x in range(tables.iedges.max_pos_as_child(u)):
                for y in range(tables.iedges.max_pos_as_child(v)):
                    full_x, full_y = lineage(tables, u, x), lineage(tables, v, y)
                    met = {(node, position): came_from for node, position, came_from in full_y}
                    node, position, came_from = next(step for step in full_x if step[:2] in met)
                    same_copy = came_from != met[(node, position)]
                    table_x = lineage(reduced, int(node_map[u]), x)
                    table_y = {node: position for node, position, _ in lineage(reduced, int(node_map[v]), y)}
                    node, position, _ = next(step for step in table_x if step[0] in table_y)
                    assert (position == table_y[node]) == same_copy

    @pytest.mark.parametrize("seed", range(5))
    def test_keeps_only_duplication_nodes_and_lineage_ends(self, seed):
        tables = random_tables(seed, recombination=0.3)
        samples = [int(u) for u in tables.sample_nodes()]
        node_map = tables.copy()._simplify(samples, keep="duplication_nodes")
        for u in np.flatnonzero(node_map != gigl.NULL):
            u = int(u)
            iedges = [tables.iedges[i] for i in tables.iedges.ids_for_child(u)]
            has_duplication = any(
                a.parent == b.parent
                and min(a.parent_left, a.parent_right) < max(b.parent_left, b.parent_right)
                and min(b.parent_left, b.parent_right) < max(a.parent_left, a.parent_right)
                for a, b in itertools.combinations(iedges, 2)
            )
            # A lineage end: a root, or a node with positions that inherit nothing
            inherited = sum(ie.child_right - ie.child_left for ie in iedges)
            has_end = not iedges or inherited < tables.iedges.max_pos_as_child(u)
            assert u in samples or has_duplication or has_end

    def test_unknown_rule(self):
        tables = self.duplication_below_a_split()
        with pytest.raises(ValueError, match="Unknown rule"):
            tables._simplify([3, 4], keep="splits")
