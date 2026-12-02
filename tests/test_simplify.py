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


def check_invariants(gig, samples, horizon=None, non_coalescent="remove"):
    """
    The invariants of simplify() (see its docstring), for these samples of a GIG
    """
    tables = gig.tables.copy()
    node_map = tables.simplify(samples, horizon=horizon, non_coalescent=non_coalescent)
    # The mutation flags that simplify keeps (rather than checking them) really hold
    assert tables.mutations.flags & gigl.ValidFlags.MUTATIONS_ALL == gigl.ValidFlags.MUTATIONS_ALL
    tables.validate(gigl.ValidFlags.MUTATIONS_ALL, recheck=True)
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
    again.simplify(horizon=horizon, non_coalescent=non_coalescent)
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
        # The founders' common ancestor (at time +inf) is an input root, kept by both
        ts, ts_node_map = gig.to_tree_sequence(infinite_time=11).simplify(
            samples, filter_individuals=False, keep_input_roots=True, map_nodes=True
        )
        ours = tables.graph().to_tree_sequence(infinite_time=11).dump_tables()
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


def founders_continued(gens=3, seed=1):
    """
    A forward simulation of a few generations, from founders with an msprime-generated
    history (above the founders, at time ``gens``)
    """
    from giglib.tools.simulation.microsatellites_backward import microsatellites_tree_sequence

    loci = ((200, "AT"), (500, "CAG"), (800, "GATA"))
    ts = microsatellites_tree_sequence(
        5, 1000, loci, max_units=10, population_size=1e4, recombination_rate=1e-6, mutation_rate=1e-3, random_seed=seed
    )
    sim = DTWF_microsatellite_sim([], mutation_rate=0.2, min_chain_length=100, max_gap=40)
    return sim.run_from_tree_sequence(ts, dict(loci), gens, random_seed=seed)


def iedges_by_original_ids(tables, node_map):
    """The iedges of simplified tables, with their nodes given by their original IDs"""
    original = {int(new): old for old, new in enumerate(node_map) if new != gigl.NULL}
    return {
        (original[ie.child], original[ie.parent], ie.child_left, ie.child_right, ie.parent_left, ie.parent_right)
        for ie in tables.iedges
    }


class TestHorizon:
    """
    Restricted simplification, with a horizon: lineages are only traced back to it, and
    nodes at or above it are kept unchanged
    """

    @pytest.mark.parametrize("seed", range(1, 4))
    def test_invariants(self, seed):
        gig = founders_continued(seed=seed)
        check_invariants(gig, [int(u) for u in gig.sample_nodes(time=0).ids], horizon=3)
        check_invariants(gig, some_nodes(gig, seed), horizon=3)

    @pytest.mark.parametrize("seed", range(5))
    def test_invariants_random_tables(self, seed):
        gig = random_tables(seed, recombination=0.3).graph()
        horizon = np.median(gig.tables.nodes.time)
        check_invariants(gig, [int(u) for u in gig.sample_nodes().ids], horizon=horizon)

    def test_history_unchanged(self):
        # The founders' msprime-generated history (at or above time 3) is kept: every node,
        # and every iedge between them
        gig = founders_continued()
        tables = gig.tables.copy()
        node_map = tables.simplify(gig.sample_nodes(time=0).ids, horizon=3)
        history = np.flatnonzero(gig.tables.nodes.time >= 3)
        assert np.all(node_map[history] != gigl.NULL)
        assert np.all(tables.nodes.time[node_map[history]] == gig.tables.nodes.time[history])
        before = {
            (ie.child, ie.parent, ie.child_left, ie.child_right, ie.parent_left, ie.parent_right)
            for ie in gig.tables.iedges
            if gig.tables.nodes.time[ie.child] >= 3
        }
        after = {iedge for iedge in iedges_by_original_ids(tables, node_map) if gig.tables.nodes.time[iedge[0]] >= 3}
        assert after == before

    def test_as_if_the_history_were_samples(self):
        # Below the horizon, the result is that of a full simplification keeping the nodes
        # at or above it as samples
        gig = founders_continued()
        samples = [int(u) for u in gig.sample_nodes(time=0).ids]
        with_horizon = gig.tables.copy()
        node_map = with_horizon.simplify(samples, horizon=3)
        full = gig.tables.copy()
        history = [int(u) for u in np.flatnonzero(gig.tables.nodes.time >= 3)]
        full_node_map = full.simplify(samples + history)
        times = gig.tables.nodes.time

        def below(iedges):
            return {iedge for iedge in iedges if times[iedge[0]] < 3}

        assert below(iedges_by_original_ids(with_horizon, node_map)) == below(
            iedges_by_original_ids(full, full_node_map)
        )
        assert len(below(iedges_by_original_ids(with_horizon, node_map))) > 0

    def test_only_the_samples_are_flagged(self):
        gig = founders_continued()
        samples = [int(u) for u in gig.sample_nodes(time=0).ids]
        simplified = gig.simplify(samples, horizon=3)
        assert [int(u) for u in simplified.sample_nodes().ids] == list(range(len(samples)))

    def test_history_iedges_not_merged(self):
        # Node 1 (at the horizon) inherits from its parent through two touching iedges that
        # could be merged: they are kept as they are
        tables = gigl.Tables()
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)  # 0
        tables.nodes.add_row(3)  # 1
        tables.nodes.add_row(4)  # 2
        tables.iedges.add_row(0, 1, child_right=10)
        tables.iedges.add_row(1, 2, child_right=5)
        tables.iedges.add_row(1, 2, child_left=5, child_right=10, parent_left=5, parent_right=10)
        tables.sort()
        tables.validate()
        node_map = tables.simplify([0], horizon=3)
        rows = [tables.iedges[i] for i in tables.iedges.ids_for_child(int(node_map[1]))]
        assert [(ie.child_left, ie.child_right, ie.parent_left, ie.parent_right) for ie in rows] == [
            (0, 5, 0, 5),
            (5, 10, 5, 10),
        ]

    def test_horizon_above_every_node(self):
        # (random tables have no nodes at time +inf, which would be at or above any horizon)
        gig = random_tables(1, recombination=0.3).graph()
        horizon = gig.tables.nodes.time.max() + 1
        assert gig.simplify(horizon=horizon).tables == gig.simplify().tables

    def test_horizon_below_every_node(self):
        # Every node is at or above the horizon, so nothing is removed
        gig = founders_continued()
        simplified = gig.simplify(horizon=0)
        assert len(simplified.nodes) == len(gig.nodes)
        assert len(simplified.mutations) == len(gig.mutations)


def non_coalescent_example(isolated=False):
    """
    Samples 0, 1 and 2 (genomes of 20 positions, or 40 with ``isolated``): 1 and 2 coalesce
    in node 3 on 0-10, and 3 and 0 in node 4. On 10-20, 1 inherits from 4 through 3, where 3
    is not a branch point, next to where it is one, while 2 inherits from 4
    directly (as in Fig. 1 of Fritze et al. 2025). With ``isolated``, 1 inherits from 4
    directly on 20-30, and through 3 again on 30-40, an isolated non-coalescent region of 3
    """
    tables = gigl.Tables()
    for _ in range(3):
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
    tables.nodes.add_row(1)  # 3
    tables.nodes.add_row(2)  # 4
    length = 40 if isolated else 20
    tables.iedges.add_row(0, 4, child_right=length)
    tables.iedges.add_row(2, 3, child_right=10)
    tables.iedges.add_row(2, 4, child_left=10, child_right=length, parent_left=10, parent_right=length)
    tables.iedges.add_row(3, 4, child_right=length)
    if isolated:
        tables.iedges.add_row(1, 3, child_right=20)
        tables.iedges.add_row(1, 4, child_left=20, child_right=30, parent_left=20, parent_right=30)
        tables.iedges.add_row(1, 3, child_left=30, child_right=40, parent_left=30, parent_right=40)
    else:
        tables.iedges.add_row(1, 3, child_right=20)
    tables.sort()
    tables.validate()
    return tables


def iedge_set(tables):
    return {(ie.child, ie.parent, ie.child_left, ie.child_right) for ie in tables.iedges}


class TestNonCoalescent:
    """
    Keeping or removing the non-coalescent regions of kept nodes, where lineages pass through
    them without splitting or being copied
    """

    def test_remove(self):
        # Node 3 is bypassed on 10-20: 1 inherits from 4 directly there
        tables = non_coalescent_example()
        tables.simplify([0, 1, 2], non_coalescent="remove")
        assert (1, 4, 10, 20) in iedge_set(tables)
        assert (1, 3, 0, 10) in iedge_set(tables)

    @pytest.mark.parametrize("non_coalescent", ["adjacent", "keep"])
    def test_adjacent_region_kept(self, non_coalescent):
        # Node 3 is kept on 10-20, next to where it is a branch point: one fewer iedge
        tables = non_coalescent_example()
        before = iedge_set(tables)
        tables.simplify([0, 1, 2], non_coalescent=non_coalescent)
        assert iedge_set(tables) == before
        removed = non_coalescent_example()
        removed.simplify([0, 1, 2], non_coalescent="remove")
        assert len(tables.iedges) == len(removed.iedges) - 1

    def test_isolated_region(self):
        # On 30-40, node 3 is not a branch point, away from where it is one:
        # only "keep" keeps it there
        adjacent = non_coalescent_example(isolated=True)
        adjacent.simplify([0, 1, 2], non_coalescent="adjacent")
        assert (1, 3, 0, 20) in iedge_set(adjacent)
        assert (1, 4, 20, 40) in iedge_set(adjacent)
        keep = non_coalescent_example(isolated=True)
        keep.simplify([0, 1, 2], non_coalescent="keep")
        assert (1, 3, 30, 40) in iedge_set(keep)

    def test_node_not_kept_anywhere(self):
        # A node that is never a branch point is removed whatever the option
        tables = gigl.Tables()
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
        tables.nodes.add_row(1)
        tables.nodes.add_row(2)
        tables.iedges.add_row(0, 1, child_right=10)
        tables.iedges.add_row(1, 2, child_right=10)
        tables.sort()
        tables.validate()
        tables.simplify([0], non_coalescent="keep")
        assert len(tables.nodes) == 2  # the sample, and the root where its lineage ends

    def test_bad_option(self):
        with pytest.raises(ValueError, match="non_coalescent"):
            non_coalescent_example().simplify([0, 1, 2], non_coalescent="unary")

    @pytest.mark.parametrize("non_coalescent", ["adjacent", "keep"])
    @pytest.mark.parametrize("seed", range(4))
    def test_invariants_random_tables(self, non_coalescent, seed):
        gig = random_tables(seed, recombination=0.3).graph()
        check_invariants(gig, [int(u) for u in gig.sample_nodes().ids], non_coalescent=non_coalescent)
        check_invariants(gig, some_nodes(gig, seed), non_coalescent=non_coalescent)

    @pytest.mark.parametrize("non_coalescent", ["adjacent", "keep"])
    @pytest.mark.parametrize("seed", range(1, 4))
    def test_invariants_simulations(self, non_coalescent, seed):
        loci = ((20, 2, 5), (70, 3, 4), (120, 2, 6))
        sim = DTWF_microsatellite_sim(loci, mutation_rate=0.2, min_chain_length=100, max_gap=20)
        gig = sim.run(num_diploids=5, seq_lens=[200], gens=8, random_seed=seed)
        check_invariants(gig, [int(u) for u in gig.sample_nodes(time=0).ids], non_coalescent=non_coalescent)
        gig = DTWF_one_break_no_rec_inversions_slow_sim().run(
            num_diploids=6, seq_lens=[100, 50], gens=10, random_seed=seed
        )
        check_invariants(gig, [int(u) for u in gig.sample_nodes(time=0).ids], non_coalescent=non_coalescent)
        gig = sim_single_origin(6, 40, duplication_rate=0.1, deletion_rate=0.03, mean_length=5, random_seed=seed)
        check_invariants(gig, [int(u) for u in gig.sample_nodes().ids], non_coalescent=non_coalescent)

    @pytest.mark.parametrize("non_coalescent", ["adjacent", "keep"])
    def test_with_horizon(self, non_coalescent):
        gig = founders_continued()
        check_invariants(gig, [int(u) for u in gig.sample_nodes(time=0).ids], horizon=3, non_coalescent=non_coalescent)
