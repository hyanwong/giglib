"""
Tests for tracing single positions (Tables.lineage) and the block of homology around a
position (Tables.find_homology_block)
"""

import math

import numpy as np
import pytest

import giglib as gigl
from tests.gigutil import random_tables, two_samples


def chain_with_inversion():
    """
    A root (0), a node (1) and a sample (2). The sample's 0-10 is the node's 5-15, and
    its 10-20 is the node's 20-30, inverted. The node inherits its 0-50 from the root.
    """
    tables = gigl.Tables()
    tables.nodes.add_row(2)
    tables.nodes.add_row(1)
    tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
    tables.iedges.add_row(2, 1, child_left=0, child_right=10, parent_left=5, parent_right=15)
    tables.iedges.add_row(2, 1, child_left=10, child_right=20, parent_left=30, parent_right=20)
    tables.iedges.add_row(1, 0, child_left=0, child_right=50, parent_left=0, parent_right=50)
    tables.sort()
    tables.validate()
    return tables


class TestLineage:
    def test_path(self):
        steps = chain_with_inversion().lineage(2, 3)
        assert [(s.node, s.position, s.chromosome) for s in steps] == [(2, 3, 0), (1, 8, 0), (0, 8, 0)]
        assert steps[0].iedge == gigl.NULL
        # The span is limited by the sample's iedge, below both ancestors
        assert [(s.span.left, s.span.right) for s in steps] == [(0, math.inf), (0, 10), (0, 10)]
        assert steps[2].to_node.position(3) == 8

    def test_inverted(self):
        steps = chain_with_inversion().lineage(2, 12)
        assert [(s.node, s.position) for s in steps] == [(2, 12), (1, 27), (0, 27)]
        assert steps[1].to_node.is_reversing
        assert (steps[2].span.left, steps[2].span.right) == (10, 20)

    def test_node_position(self):
        steps = chain_with_inversion().lineage(2, 12)
        assert steps[1].node_position == gigl.NodePosition(1, gigl.Locus(27, 0))
        node, (position, chromosome) = steps[1].node_position
        assert (node, position, chromosome) == (1, 27, 0)

    def test_until(self):
        tables = chain_with_inversion()
        steps = tables.lineage(2, 3, until={gigl.NodePosition(1, gigl.Locus(8, 0))})
        assert [(s.node, s.position) for s in steps] == [(2, 3), (1, 8)]
        # The starting position itself doesn't stop it
        assert len(tables.lineage(2, 3, until={gigl.NodePosition(2, gigl.Locus(3, 0))})) == 3
        assert len(tables.lineage(2, 3, until={gigl.NodePosition(1, gigl.Locus(9, 0))})) == 3

    def test_no_parent(self):
        steps = chain_with_inversion().lineage(0, 7)
        assert len(steps) == 1
        assert (steps[0].node, steps[0].position) == (0, 7)

    def test_overlapping_iedges(self):
        # Bisection on the left ends only finds the iedge above a position if a child's
        # iedges don't overlap, so that is required
        tables = gigl.Tables()
        tables.nodes.add_row(1)
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
        tables.iedges.add_row(1, 0, child_left=0, child_right=100)
        tables.iedges.add_row(1, 0, child_left=10, child_right=20)
        tables.iedges.set_bitflag(gigl.ValidityFlags.IEDGES_FOR_TRACING | gigl.ValidityFlags.IEDGES_WITHIN_CHILD_SORTED)
        with pytest.raises(ValueError, match="non-overlapping"):
            tables.iedges.id_for_child_at(1, 30)
        with pytest.raises(ValueError, match="NONOVERLAPPING"):
            tables.lineage(1, 30)

    def test_negative_position(self):
        with pytest.raises(ValueError, match="non-negative"):
            chain_with_inversion().lineage(2, -1)


def block(tables, x, **kwargs):
    return tables.find_homology_block(1, 2, x, **kwargs)


def spans(h):
    return (h.u.left, h.u.right), (h.v.left, h.v.right), h.mrca, (h.mrca_segment.left, h.mrca_segment.right)


class TestFindHomologyBlock:
    # Each test uses two_samples: a root (0) and two samples, u (1) and v (2)

    @pytest.mark.parametrize("guess", [None, 5, 15])
    def test_identical(self, guess):
        tables = two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)])
        assert spans(block(tables, 5, guess=guess)) == ((0, 20), (0, 20), 0, (0, 20))

    @pytest.mark.parametrize("guess", [None, 3, 19])
    def test_offset(self, guess):
        # v has 5 extra positions at its start
        tables = two_samples([(0, 20, 0, 20)], [(5, 25, 0, 20)])
        assert spans(block(tables, 3, guess=guess)) == ((0, 20), (5, 25), 0, (0, 20))

    @pytest.mark.parametrize("guess", [None, 3, 15])
    def test_span_limited_by_an_iedge(self, guess):
        # u inherits the root's 0-20 through two iedges, so the block is one of them
        tables = two_samples([(0, 10, 0, 10), (10, 20, 10, 20)], [(0, 20, 0, 20)])
        assert spans(block(tables, 3, guess=guess)) == ((0, 10), (0, 10), 0, (0, 10))
        assert spans(block(tables, 12, guess=guess)) == ((10, 20), (10, 20), 0, (10, 20))

    @pytest.mark.parametrize("guess", [None, 0, 10])
    def test_inverted(self, guess):
        # v has the root's 0-20 inverted
        tables = two_samples([(0, 20, 0, 20)], [(0, 20, 20, 0)])
        h = block(tables, 3, guess=guess)
        assert spans(h) == ((0, 20), (20, 0), 0, (0, 20))
        assert h.is_reversed
        assert h.map.position(3) == 16

    @pytest.mark.parametrize("guess", [None, 0, 7])
    def test_deleted(self, guess):
        # v lacks the root's 5-15, so position 10 of u has no homologue
        tables = two_samples([(0, 20, 0, 20)], [(0, 5, 0, 5), (5, 10, 15, 20)])
        assert block(tables, 10, guess=guess) is None

    def test_duplicated(self):
        # v has two copies of the root's 0-10: without a guess, the block is of the first
        # (closest homologues tie); with a guess, it's the copy that the guess is in
        tables = two_samples([(0, 10, 0, 10)], [(0, 10, 0, 10), (10, 20, 0, 10)])
        assert spans(block(tables, 3)) == ((0, 10), (0, 10), 0, (0, 10))
        assert spans(block(tables, 3, guess=2)) == ((0, 10), (0, 10), 0, (0, 10))
        assert spans(block(tables, 3, guess=15)) == ((0, 10), (10, 20), 0, (0, 10))

    def test_same_genome(self):
        tables = two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)])
        with pytest.raises(ValueError, match="different genomes"):
            tables.find_homology_block(1, 1, 5)

    @pytest.mark.parametrize("kwargs", [{"x": -1}, {"x": 3, "guess": -1}])
    def test_negative_position_or_guess(self, kwargs):
        tables = two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)])
        with pytest.raises(ValueError, match="non-negative"):
            block(tables, **kwargs)

    def test_graph(self):
        gig = two_samples([(0, 20, 0, 20)], [(5, 25, 0, 20)]).graph()
        assert gig.find_homology_block(gig.nodes[1], gig.nodes[2], 3, guess=3) == block(gig.tables, 3)


def short_deletions_in_v():
    # A root of 60 positions: u inherits all of it, and v lacks its 30-31 and 42-47 (so u's
    # 32-41 are a short block between two gaps)
    return two_samples([(0, 60, 0, 60)], [(0, 30, 0, 30), (30, 40, 32, 42), (40, 52, 48, 60)])


class TestFindHomologyBlockExtent:
    # With return_empty_stretch, find_homology_block also gives a stretch of u around the position
    # where, moving the guess with the position, no block would be found either

    def test_insertion_in_u(self):
        # u has 3 extra positions (with no parent) after its 10th
        tables = two_samples([(0, 10, 0, 10), (13, 23, 10, 20)], [(0, 20, 0, 20)])
        assert block(tables, 11, guess=10, return_empty_stretch=True) == (None, gigl.Segment(10, 13, 0))

    def test_deletion_in_v(self):
        # v lacks the root's 5-15, so u's 5-15 have no homologue
        tables = two_samples([(0, 20, 0, 20)], [(0, 5, 0, 5), (5, 10, 15, 20)])
        assert block(tables, 10, guess=0, return_empty_stretch=True) == (None, gigl.Segment(10, 15, 0))

    def test_not_below_a_guess_of_zero(self):
        tables = two_samples([(0, 10, 0, 10), (13, 23, 10, 20)], [(0, 20, 0, 20)])
        assert block(tables, 12, guess=0, return_empty_stretch=True) == (None, gigl.Segment(12, 13, 0))

    def test_block_found(self):
        tables = two_samples([(0, 20, 0, 20)], [(5, 25, 0, 20)])
        assert block(tables, 3, guess=3, return_empty_stretch=True) == (block(tables, 3), None)

    def test_needs_a_guess(self):
        tables = two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)])
        with pytest.raises(ValueError, match="needs a guess"):
            block(tables, 3, return_empty_stretch=True)

    @pytest.mark.parametrize(
        "tables",
        [
            two_samples([(0, 10, 0, 10), (13, 23, 10, 20)], [(0, 20, 0, 20)]),
            two_samples([(0, 20, 0, 20)], [(0, 5, 0, 5), (5, 10, 15, 20)]),
            short_deletions_in_v(),
        ],
    )
    def test_nothing_found_in_the_stretch(self, tables):
        # Checked at every position and guess: wherever nothing is found, nothing is found
        # anywhere in the stretch either, with the guess moved by the same amount
        u_length = tables.iedges.max_pos_as_child(1)
        for x in range(u_length):
            for guess in range(tables.iedges.max_pos_as_child(2)):
                found, stretch = block(tables, x, guess=guess, return_empty_stretch=True)
                if found is not None:
                    assert stretch is None
                    continue
                assert stretch.left <= x < stretch.right
                for other in range(stretch.left, min(stretch.right, u_length)):
                    assert block(tables, other, guess=guess + other - x) is None

    @pytest.mark.parametrize("seed", [1, 3, 10])  # (seeds with many stretches longer than one position)
    def test_nothing_found_in_the_stretch_of_random_tables(self, seed):
        # The same check in small random GIGs, with inversions (positions that move in
        # opposite directions), duplications (several homologues), deletions and unequal
        # crossovers, with and without a cache, and for searches that stop early
        tables = random_tables(seed, recombination=0.3)
        u, *others = (int(x) for x in np.flatnonzero(tables.nodes.flags & gigl.NODE_IS_SAMPLE))
        u_length = tables.iedges.max_pos_as_child(u)
        for v in others[:2]:
            for max_steps, cache in [(1, None), (3, {}), (20, {})]:
                for x in range(u_length):
                    for guess in range(tables.iedges.max_pos_as_child(v)):
                        found, stretch = tables.find_homology_block(
                            u, v, x, guess=guess, max_steps=max_steps, cache=cache, return_empty_stretch=True
                        )
                        if found is not None:
                            continue
                        for other in range(max(stretch.left, x - guess), min(stretch.right, u_length)):
                            assert (
                                tables.find_homology_block(u, v, other, guess=guess + other - x, max_steps=max_steps)
                                is None
                            )

    def test_other_chromosome(self):
        # u and v inherit the root's chromosome 1, with an insertion in u: the stretch is
        # on chromosome 1, and isn't limited by the iedges of chromosome 0
        tables = gigl.Tables()
        tables.nodes.add_row(1)
        for _ in range(2):
            tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
        for child in (1, 2):
            tables.iedges.add_row(child, 0, child_left=0, child_right=20, parent_left=0, parent_right=20)
        tables.iedges.add_row(
            1, 0, child_left=0, child_right=10, parent_left=0, parent_right=10, child_chromosome=1, parent_chromosome=1
        )
        tables.iedges.add_row(
            1,
            0,
            child_left=15,
            child_right=25,
            parent_left=10,
            parent_right=20,
            child_chromosome=1,
            parent_chromosome=1,
        )
        tables.iedges.add_row(
            2, 0, child_left=0, child_right=20, parent_left=0, parent_right=20, child_chromosome=1, parent_chromosome=1
        )
        tables.sort()
        tables.validate()
        found = tables.find_homology_block(
            1, 2, 12, guess=10, u_chromosome=1, v_chromosome=1, return_empty_stretch=True
        )
        assert found == (None, gigl.Segment(10, 15, 1))

    def test_graph(self):
        gig = short_deletions_in_v().graph()
        assert gig.find_homology_block(1, 2, 31, guess=31, return_empty_stretch=True) == block(
            gig.tables, 31, guess=31, return_empty_stretch=True
        )


class TestFindHomologyBlockSimulated:
    """
    In genomes simulated backward with msprime, with microsatellites, the block around a
    position matches the closest homology found by find_homology, and the local search,
    from a guess in proportion to the genomes' lengths, finds the same block
    """

    @pytest.fixture(scope="class")
    @classmethod
    def gig(cls):
        from giglib.tools.simulation.microsatellites_backward import sim_microsatellites_backward

        loci = [(x, "AT") for x in range(500, 20000, 1000)]
        return sim_microsatellites_backward(
            4,
            20000,
            loci,
            max_units=10,
            population_size=1e4,
            recombination_rate=1e-7,
            mutation_rate=1e-3,
            random_seed=1,
        )

    def test_blocks(self, gig):
        rng = np.random.default_rng(1)
        samples = gig.sample_nodes().ids
        for _ in range(30):
            u, v = (int(s) for s in rng.choice(samples, 2, replace=False))
            x = int(rng.integers(gig.sequence_length(u)))
            h = gig.find_homology_block(u, v, x)
            closest = [r for r in gig.find_homology(u, v, mode="closest_homologues_of_u") if r.u.left <= x < r.u.right]
            if h is None:
                assert closest == []
                continue
            assert h.u.left <= x < h.u.right
            # The same homologue, and MRCA, as find_homology
            assert (h.mrca, h.map.position(x)) in {(r.mrca, r.map.position(x)) for r in closest}
            guess = x * gig.sequence_length(v) // gig.sequence_length(u)
            assert gig.find_homology_block(u, v, x, guess=guess) == h

    def test_cache_emptied_when_the_tables_change(self, gig):
        # After simplifying, node IDs refer to different genomes, so the lineages cached
        # before mustn't be reused
        tables = gig.dump_tables()
        samples = [int(u) for u in gig.sample_nodes().ids]
        cache = {}
        for x in range(0, gig.sequence_length(samples[0]), 50):
            tables.find_homology_block(samples[0], samples[1], x, guess=x, cache=cache)
        tables.simplify(samples[::-1])  # (so node 0 is now the last sample)
        for x in range(0, tables.iedges.max_pos_as_child(0), 50):
            assert tables.find_homology_block(0, 1, x, guess=x, cache=cache) == tables.find_homology_block(
                0, 1, x, guess=x
            )

    def test_cache_after_adding_rows(self):
        # Samples 1 and 2 have separate roots (0 and 3), so no homology. Then a common
        # ancestor of the roots is added: the cache is kept (no existing rows changed), and
        # the lineages traced before continue to it, so the block through it is found
        tables = gigl.Tables()
        tables.nodes.add_row(1)  # 0
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)  # 1
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)  # 2
        tables.nodes.add_row(1)  # 3
        tables.iedges.add_row(1, 0, child_right=20)
        tables.iedges.add_row(2, 3, child_right=20)
        tables.sort()
        tables.validate()
        cache = {}
        assert block(tables, 5, guess=5, cache=cache) is None
        ancestor = tables.nodes.add_row(2)
        tables.iedges.add_row(0, ancestor, child_right=20)
        tables.iedges.add_row(3, ancestor, child_right=20)
        tables.sort()
        tables.validate()
        found = block(tables, 5, guess=5, cache=cache)
        assert found == block(tables, 5, guess=5)
        assert found.mrca == ancestor

    def test_cache_after_adding_unvalidated_rows(self):
        # An overlapping iedge is added above sample 1 without validating: a cached search
        # mustn't use the steps through it, but raise, as a search without the cache does
        tables = two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)])
        cache = {}
        block(tables, 5, guess=5, cache=cache)
        other = tables.nodes.add_row(2)
        tables.iedges.add_row(1, other, child_right=20)
        with pytest.raises(ValueError, match="not been validated"):
            block(tables, 5, guess=5)
        with pytest.raises(ValueError, match="not been validated"):
            block(tables, 5, guess=5, cache=cache)

    def test_unvalidated_rows_above_an_ancestor(self):
        # An iedge is added above the root (0) without validating: tracing from sample 1
        # reaches the root, so raises
        tables = two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)])
        other = tables.nodes.add_row(2)
        tables.iedges.add_row(0, other, child_right=20)
        with pytest.raises(ValueError, match="node 0 include rows that have not been validated"):
            block(tables, 5, guess=5)

    @pytest.mark.parametrize("in_order", [True, False])
    def test_cache(self, gig, in_order):
        # Reusing the lineages traced by earlier searches (in order along u, as when walking
        # along a chain, or in any order) gives the same blocks as tracing them in full
        u, v = (int(s) for s in gig.sample_nodes().ids[:2])
        positions = list(range(0, gig.sequence_length(u), 7))
        if not in_order:
            np.random.default_rng(1).shuffle(positions)
        cache = {}
        for x in positions:
            guess = x * gig.sequence_length(v) // gig.sequence_length(u)
            assert gig.find_homology_block(u, v, x, guess=guess, cache=cache) == gig.find_homology_block(
                u, v, x, guess=guess
            )
