"""
Tests for giglib.tools.recombination: the rules for placing crossovers using homology
"""

import numpy as np
import pytest

import giglib as gigl
from giglib.tools import recombination
from tests.gigutil import two_samples


def allowed(tables, **kwargs):
    params = {"min_chain_length": 10, "max_gap": 5, **kwargs}
    return recombination.allowed_crossovers(tables, 1, 2, **params)


class TestAllowedCrossovers:
    def test_identical_genomes(self):
        # u and v both inherit the root's 0-20, so a crossover can go anywhere
        tables = two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)])
        assert allowed(tables) == [(0, 20, 0)]

    def test_offset(self):
        # v has an extra 5 positions at its start, so its positions are u's plus 5
        tables = two_samples([(0, 20, 0, 20)], [(5, 25, 0, 20)])
        assert allowed(tables) == [(0, 20, 5)]

    def test_chain_too_short(self):
        tables = two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)])
        assert allowed(tables, min_chain_length=21) == []

    def test_not_in_reversed_blocks(self):
        # v has the root's 10-20 inverted: the chain is long enough, but a crossover can
        # only go where u and v are in the same orientation
        tables = two_samples([(0, 30, 0, 30)], [(0, 10, 0, 10), (10, 20, 20, 10), (20, 30, 20, 30)])
        assert allowed(tables, max_gap=10) == [(0, 10, 0), (20, 30, 0)]

    def test_excluded_regions(self):
        # Regions excluded in u, and in v (in v's coordinates, 5 more than u's)
        tables = two_samples([(0, 20, 0, 20)], [(5, 25, 0, 20)])
        assert allowed(tables, u_excluded=[(2, 4)], v_excluded=[(15, 20)]) == [(0, 2, 5), (4, 10, 5), (15, 20, 5)]


class TestRandomCrossover:
    def test_breaks_inside_both_genomes(self):
        rng = np.random.default_rng(1)
        breaks = {recombination.random_crossover([(0, 20, 5)], rng) for _ in range(500)}
        # Each break is between two positions of the stretch, so after its first position
        assert breaks == {(x, x + 5) for x in range(1, 20)}

    def test_uniform_over_all_breaks(self):
        # A stretch of 2 positions has 1 break, and one of 10 positions has 9
        rng = np.random.default_rng(1)
        lefts = [recombination.random_crossover([(0, 2, 0), (100, 110, 0)], rng)[0] for _ in range(1000)]
        assert 0.05 < np.mean([x == 1 for x in lefts]) < 0.15

    def test_uniform_over_breaks_not_offsets(self):
        # Breaks 1 to 9 are allowed with offset 0, and breaks 6 to 9 also with offset 100
        # (e.g. a region with two copies in v): each break is equally likely, and at a break
        # with two offsets, each offset is equally likely
        rng = np.random.default_rng(1)
        crossovers = [recombination.random_crossover([(0, 10, 0), (5, 10, 100)], rng) for _ in range(9000)]
        u_breaks = [u_break for u_break, _ in crossovers]
        assert 0.42 < np.mean([u_break >= 6 for u_break in u_breaks]) < 0.47  # 4 of 9 breaks
        offsets = [v_break - u_break for u_break, v_break in crossovers if u_break >= 6]
        assert 0.47 < np.mean([offset == 100 for offset in offsets]) < 0.53

    def test_nested_stretches(self):
        # Stretch i is (0, i + 3) with offset 10 * i, so its breaks are 1 to i + 2: offset
        # 10 * i is allowed only at breaks up to i + 2
        allowed = [(0, i + 3, 10 * i) for i in range(9)]
        rng = np.random.default_rng(1)
        for _ in range(200):
            u_break, v_break = recombination.random_crossover(allowed, rng)
            assert 1 <= u_break <= 10
            assert u_break <= (v_break - u_break) // 10 + 2

    def test_nowhere_allowed(self):
        rng = np.random.default_rng(1)
        assert recombination.random_crossover([], rng) is None
        assert recombination.random_crossover([(3, 4, 0)], rng) is None


def sampled(tables, n=300, seed=1, **kwargs):
    """The set of crossovers chosen by sample_crossover between genomes 1 and 2, in n draws"""
    params = {"min_chain_length": 10, "max_gap": 5, **kwargs}
    params.setdefault("u_length", tables.iedges.max_pos_as_child(1, chromosome=0))
    params.setdefault("v_length", tables.iedges.max_pos_as_child(2, chromosome=0))
    rng = np.random.default_rng(seed)
    return {recombination.sample_crossover(tables, 1, 2, rng, **params) for _ in range(n)}


def all_breaks(allowed_stretches):
    return {(x, x + offset) for left, right, offset in allowed_stretches for x in range(left + 1, right)}


class TestSampleCrossover:
    def test_identical_genomes(self):
        tables = two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)])
        assert sampled(tables) == {(x, x) for x in range(1, 20)}

    def test_offset(self):
        tables = two_samples([(0, 20, 0, 20)], [(5, 25, 0, 20)])
        assert sampled(tables) == all_breaks(allowed(tables))

    def test_excluded_regions(self):
        tables = two_samples([(0, 20, 0, 20)], [(5, 25, 0, 20)])
        excluded = {"u_excluded": [(2, 4)], "v_excluded": [(15, 20)]}
        assert sampled(tables, **excluded) == all_breaks(allowed(tables, **excluded))

    def test_chain_across_a_gap(self):
        # u has 3 extra positions (with no parent) after its 10th: the chain has 20
        # homologous positions, but spans 23 positions of u, which is its length
        tables = two_samples([(0, 10, 0, 10), (13, 23, 10, 20)], [(0, 20, 0, 20)])
        expected = all_breaks(allowed(tables, min_chain_length=23))
        assert expected == {(x, x) for x in range(1, 10)} | {(x, x - 3) for x in range(14, 23)}
        assert sampled(tables, min_chain_length=23) == expected
        assert allowed(tables, min_chain_length=24) == []
        # (with no crossover allowed, every draw gives None, so a few draws are enough)
        assert sampled(tables, n=5, min_chain_length=24) == {None}
        assert sampled(tables, n=5, min_chain_length=20, max_gap=2) == {None}

    def test_not_in_reversed_blocks(self):
        tables = two_samples([(0, 30, 0, 30)], [(0, 10, 0, 10), (10, 20, 20, 10), (20, 30, 20, 30)])
        assert sampled(tables, max_gap=10) == all_breaks(allowed(tables, max_gap=10))

    def test_chain_across_a_paralogous_block(self, monkeypatch):
        # u has an extra copy of the root's 0-2 after its 10th position (as when u has more
        # repeat units than v): the copy's block isn't colinear with the blocks either side,
        # so the chain skips it, as part of a gap of 2, and spans 22 positions of u. The breaks are found
        # by walking the chain, without falling back to listing every allowed crossover
        tables = two_samples([(0, 10, 0, 10), (10, 12, 0, 2), (12, 22, 10, 20)], [(0, 20, 0, 20)])
        expected = all_breaks(allowed(tables, min_chain_length=20))
        assert expected == {(x, x) for x in range(1, 10)} | {(x, x - 2) for x in range(13, 22)}

        def no_fall_back(*args, **kwargs):
            raise AssertionError("fell back to allowed_crossovers")

        monkeypatch.setattr(recombination, "allowed_crossovers", no_fall_back)
        assert sampled(tables, min_chain_length=20) == expected

    def test_chain_across_short_deletions_in_v(self):
        # v lacks the root's 100-104 and 140-159: the chain crosses both gaps, and the
        # block between them (u's 105-140) is found rather than skipped
        tables = two_samples([(0, 200, 0, 200)], [(0, 100, 0, 100), (100, 135, 105, 140), (135, 175, 160, 200)])
        expected = all_breaks(allowed(tables, min_chain_length=200, max_gap=20))
        assert (120, 115) in expected
        assert sampled(tables, n=3000, min_chain_length=200, max_gap=20) == expected

    def test_long_insertion_in_u_skipped_in_one_stab(self):
        # u has 30 extra positions (with no parent) after its 10th, more than max_gap: one
        # stab finds nothing there, and the walk moves past all of them, rather than
        # stabbing each position of the gap
        tables = two_samples([(0, 10, 0, 10), (40, 60, 10, 30)], [(0, 30, 0, 30)])
        stabs = []
        find_homology_block = tables.find_homology_block

        def recorded(u, v, position, **kwargs):
            stabs.append(position)
            return find_homology_block(u, v, position, **kwargs)

        tables.find_homology_block = recorded
        # Walk the chain once, from a block of homology at u's 0-10
        start = find_homology_block(1, 2, 5, guess=5)
        length = recombination._chain_length(
            tables, 1, 2, start, (0, 60), 30, enough=60, max_gap=5, lineages={}, chromosome=0
        )
        assert length == 10
        assert [x for x in stabs if 10 <= x < 40] == [15, 10]  # the far end of the gap, then its start

    def test_chain_too_short(self):
        tables = two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)])
        assert sampled(tables, n=5, min_chain_length=21) == {None}  # (every draw gives None)

    def test_far_block_leads_nowhere(self):
        # After u's 0-10, both u's 10-14 and 14-16 can come next (gaps of at most 5), but
        # only 10-14 continues, to 18-40 (14-16 is 8 before it in v): the chain through
        # 10-14 spans 40 positions of u
        tables = two_samples([(0, 10, 0, 10), (10, 14, 15, 19), (14, 16, 10, 12), (18, 40, 20, 42)], [(0, 42, 0, 42)])
        expected = all_breaks(allowed(tables, min_chain_length=30))
        assert {(5, 5), (30, 32)} <= expected
        assert sampled(tables, min_chain_length=30) == expected

    def test_near_block_leads_nowhere(self):
        # After u's 0-10, both u's 10-12 and 12-40 can come next (gaps of at most 5), but
        # 12-40 can't follow 10-12 (it starts 7 before it in v): the chain through 12-40
        # spans 40 positions of u, and the one through 10-12 only 12
        tables = two_samples([(0, 10, 0, 10), (10, 12, 15, 17), (12, 40, 10, 38)], [(0, 42, 0, 42)])
        expected = all_breaks(allowed(tables, min_chain_length=30))
        assert {(5, 5), (30, 28)} <= expected
        assert sampled(tables, min_chain_length=30) == expected

    def test_forward_simulation(self):
        # In a forward simulation with microsatellites, each sampled crossover is allowed
        from giglib.tools.simulation.microsatellites_forward import DTWF_microsatellite_sim

        loci = ((20, 2, 5), (70, 3, 4), (120, 2, 6))
        sim = DTWF_microsatellite_sim(loci, mutation_rate=0.2, min_chain_length=100, max_gap=20)
        gig = sim.run(num_diploids=5, seq_lens=[200], gens=8, random_seed=1)
        tables = gig.tables
        now = [int(u) for u in gig.sample_nodes(time=0).ids]
        for u, v in zip(now[::2], now[1::2]):
            params = {"min_chain_length": 100, "max_gap": 20}
            allowed_breaks = all_breaks(recombination.allowed_crossovers(tables, u, v, **params))
            rng = np.random.default_rng(1)
            for _ in range(50):
                breaks = recombination.sample_crossover(
                    tables,
                    u,
                    v,
                    rng,
                    u_length=gig.sequence_length(u),
                    v_length=gig.sequence_length(v),
                    **params,
                )
                assert breaks in allowed_breaks

    def test_guess_can_find_an_older_copy(self):
        # A inherits R's 0-20, u inherits A's 0-20, and v has A's 0-20 (the allelic copy) then
        # R's 0-20 directly (an older, paralogous copy). The guess for a break of u in its
        # second half (in proportion to the lengths) falls in the older copy, which
        # allowed_crossovers doesn't allow, as its homology (mode "first_mrca") stops at A
        tables = gigl.Tables()
        R = tables.nodes.add_row(3)
        A = tables.nodes.add_row(2)
        u = tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
        v = tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
        tables.iedges.add_row(A, R, child_right=20)
        tables.iedges.add_row(u, A, child_right=20)
        tables.iedges.add_row(v, A, child_right=20)
        tables.iedges.add_row(v, R, child_left=20, child_right=40, parent_left=0, parent_right=20)
        tables.sort()
        tables.validate()
        params = {"min_chain_length": 10, "max_gap": 0}
        rng = np.random.default_rng(1)
        chosen = {
            recombination.sample_crossover(tables, u, v, rng, u_length=20, v_length=40, **params) for _ in range(300)
        }
        assert (15, 35) in chosen
        assert (15, 35) not in all_breaks(recombination.allowed_crossovers(tables, u, v, **params))

    def test_genomes_too_short_to_break(self):
        # v has a single position: no break can be proposed, and none is allowed
        tables = two_samples([(0, 20, 0, 20)], [(0, 1, 0, 1)])
        rng = np.random.default_rng(1)
        assert (
            recombination.sample_crossover(tables, 1, 2, rng, u_length=20, v_length=1, min_chain_length=1, max_gap=0)
            is None
        )


def with_map(tables, entries, node=0):
    """Make ``node`` a map node, with the given "recombination_rate" entries"""
    row = tables.nodes[node]
    flags = row.flags | gigl.NODE_HAS_RECOMBINATION_RATE
    tables.nodes[node] = row._replace(flags=flags, metadata={"recombination_rate": entries})
    tables.validate()
    return tables


def cold_middle():
    # The root's bases 5-9 are cold, and the rest have rate 1
    return {"position": [0, 5, 10, 20], "rate": [1, 0, 1]}


class TestRecombinationRates:
    def test_single_rate(self):
        tables = with_map(two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)]), [2.5])
        rates = recombination.RecombinationRates(tables, default_rate=1)
        assert rates.max_rate == 2.5
        assert [rates.rate(1, b) for b in range(1, 20)] == [2.5] * 19

    def test_map(self):
        tables = with_map(two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)]), [cold_middle()])
        rates = recombination.RecombinationRates(tables, default_rate=1)
        assert rates.max_rate == 1
        # The rate of break b is that of base b - 1
        assert [rates.rate(1, b) for b in range(1, 20)] == [1] * 5 + [0] * 5 + [1] * 9

    def test_through_an_offset(self):
        # v's bases 5-24 are the root's 0-19
        tables = with_map(two_samples([(0, 20, 0, 20)], [(5, 25, 0, 20)]), [cold_middle()])
        rates = recombination.RecombinationRates(tables, default_rate=1)
        assert [rates.rate(2, b) for b in range(6, 25)] == [1] * 5 + [0] * 5 + [1] * 9

    def test_through_an_inversion(self):
        # u's base x is the root's base 19 - x, so its bases 10-14 are cold
        tables = with_map(two_samples([(0, 20, 20, 0)], [(0, 20, 0, 20)]), [cold_middle()])
        rates = recombination.RecombinationRates(tables, default_rate=1)
        assert [rates.rate(1, b) for b in range(1, 20)] == [1] * 10 + [0] * 5 + [1] * 4

    def test_nearest_map_node(self):
        # u is a map node itself, so its own map is used, not the root's
        tables = with_map(two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)]), [cold_middle()])
        tables = with_map(tables, [3], node=1)
        rates = recombination.RecombinationRates(tables, default_rate=1)
        assert rates.max_rate == 3
        assert rates.rate(1, 7) == 3
        assert rates.rate(2, 7) == 0

    def test_non_integer_positions(self):
        # A run starting at 4.5 starts at base 5, as base 4 (from 4 to 5) has position 4
        tables = with_map(two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)]), [{"position": [0, 4.5, 20], "rate": [1, 2]}])
        rates = recombination.RecombinationRates(tables, default_rate=1)
        assert rates.rate(1, 5) == 1
        assert rates.rate(1, 6) == 2

    def test_no_map_node(self):
        # Every lineage must end at a map node
        rates = recombination.RecombinationRates(two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)]), default_rate=1)
        assert rates.max_rate == 1
        with pytest.raises(ValueError, match="ends at node 0, which isn't a map node"):
            rates.rate(1, 5)

    @pytest.mark.parametrize("metadata", [None, {}, {"other": 1}])
    def test_map_node_with_no_map(self, metadata):
        # A lineage that ends at a map node with no map has the default rate
        tables = two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)])
        flags = tables.nodes[0].flags | gigl.NODE_HAS_RECOMBINATION_RATE
        tables.nodes[0] = tables.nodes[0]._replace(flags=flags, metadata=metadata)
        tables.validate()
        rates = recombination.RecombinationRates(tables, default_rate=2)
        assert rates.max_rate == 2
        assert rates.rate(1, 5) == 2

    def test_through_a_map_node_with_no_map(self):
        # u is a map node with no map, so the trace passes through it, to the root's map
        tables = with_map(two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)]), [cold_middle()])
        tables.nodes[1] = tables.nodes[1]._replace(flags=tables.nodes[1].flags | gigl.NODE_HAS_RECOMBINATION_RATE)
        tables.validate()
        rates = recombination.RecombinationRates(tables, default_rate=1)
        assert rates.rate(1, 7) == 0

    def test_no_rate_for_the_chromosome(self):
        tables = two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)])
        tables = with_map(tables, [1], node=1)
        tables = with_map(tables, [], node=2)
        rates = recombination.RecombinationRates(tables, default_rate=1)
        assert rates.rate(1, 5) == 1
        with pytest.raises(ValueError, match="no recombination rate for chromosome 0"):
            rates.rate(2, 5)

    def test_outside_the_map(self):
        tables = with_map(two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)]), [{"position": [0, 10], "rate": [1]}])
        rates = recombination.RecombinationRates(tables, default_rate=1)
        assert rates.rate(1, 10) == 1
        with pytest.raises(ValueError, match="outside its recombination map"):
            rates.rate(1, 11)

    def test_no_break_before_the_first_position(self):
        rates = recombination.RecombinationRates(with_map(two_samples([(0, 20, 0, 20)], []), [1]), default_rate=1)
        with pytest.raises(ValueError, match="at least 1"):
            rates.rate(1, 0)

    @pytest.mark.parametrize(
        "metadata",
        [
            {"recombination_rate": 1},
            {"recombination_rate": ["1"]},
            {"recombination_rate": [True]},
            {"recombination_rate": [-1]},
            {"recombination_rate": [float("nan")]},
            {"recombination_rate": [{"position": [0, 10]}]},
            {"recombination_rate": [{"position": [0, 10], "rate": [1, 2]}]},
            {"recombination_rate": [{"position": [1, 10], "rate": [1]}]},
            {"recombination_rate": [{"position": [0, 10, 5], "rate": [1, 2]}]},
            {"recombination_rate": [{"position": [0, float("inf")], "rate": [1]}]},
            {"recombination_rate": [{"position": [0, 10], "rate": [-1]}]},
            {"recombination_rate": [{"position": [0, float("nan"), 20], "rate": [1, 2]}]},
        ],
    )
    def test_bad_metadata(self, metadata):
        tables = two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)])
        flags = tables.nodes[0].flags | gigl.NODE_HAS_RECOMBINATION_RATE
        tables.nodes[0] = tables.nodes[0]._replace(flags=flags, metadata=metadata)
        tables.validate()
        with pytest.raises(ValueError, match="map node 0"):
            _ = recombination.RecombinationRates(tables, default_rate=1).max_rate

    def test_maps_read_again_when_changed(self):
        tables = with_map(two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)]), [1])
        rates = recombination.RecombinationRates(tables, default_rate=1)
        assert rates.rate(1, 5) == 1
        with_map(tables, [2])
        assert rates.rate(1, 5) == 2
        # No longer a map node
        tables.nodes[0] = tables.nodes[0]._replace(flags=0)
        tables.validate()
        with pytest.raises(ValueError, match="isn't a map node"):
            rates.rate(1, 5)

    def test_map_changed_in_place_then_replaced(self):
        # The row's metadata is the stored object, so the old and new rows have the same
        # metadata, but replacing the row of a map node still counts as a change
        tables = with_map(two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)]), [1])
        rates = recombination.RecombinationRates(tables, default_rate=1)
        assert rates.rate(1, 5) == 1
        row = tables.nodes[0]
        row.metadata["recombination_rate"] = [3]
        tables.nodes[0] = row
        tables.validate()
        assert rates.rate(1, 5) == 3

    def test_default_rate_only_where_the_lineage_ends(self):
        # The samples inherit all of node 3, a map node with no map, which inherits its
        # 5-20 from the root (0), whose map has rate zero: so only breaks 1-5 (after bases
        # 0-4, which end at node 3) have the default rate
        tables = gigl.Tables()
        tables.nodes.add_row(2, flags=gigl.NODE_HAS_RECOMBINATION_RATE, metadata={"recombination_rate": [0]})
        for _ in range(2):
            tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
        tables.nodes.add_row(1, flags=gigl.NODE_HAS_RECOMBINATION_RATE)
        for child in (1, 2):
            tables.iedges.add_row(child, 3, child_left=0, child_right=20, parent_left=0, parent_right=20)
        tables.iedges.add_row(3, 0, child_left=5, child_right=20, parent_left=0, parent_right=15)
        tables.sort()
        tables.validate()
        rates = recombination.RecombinationRates(tables, default_rate=1)
        assert recombination.allowed_crossovers(tables, 1, 2, min_chain_length=2, max_gap=0, rates=rates) == [(0, 6, 0)]
        rng = np.random.default_rng(1)
        allowed_ = [(0, 20, 0)]
        assert {recombination.random_crossover(allowed_, rng, rates=rates, u=1) for _ in range(200)} == {
            (b, b) for b in range(1, 6)
        }

    def test_map_nodes_added_later(self):
        tables = with_map(two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)]), [1])
        rates = recombination.RecombinationRates(tables, default_rate=1)
        assert rates.max_rate == 1
        w = tables.nodes.add_row(-1, flags=gigl.NODE_HAS_RECOMBINATION_RATE, metadata={"recombination_rate": [5]})
        tables.iedges.add_row(w, 1, child_right=20)
        tables.validate()
        assert rates.max_rate == 5
        assert rates.rate(w, 5) == 5
        assert rates.rate(2, 5) == 1

    def test_break_rates_match_rate(self):
        # u has the root's 15-19 inverted, then its 0-14, and the map has runs of 4 rates
        tables = two_samples([(0, 5, 20, 15), (5, 20, 0, 15)], [(0, 20, 0, 20)])
        tables = with_map(tables, [{"position": [0, 3, 8, 16, 20], "rate": [1, 0, 2, 4]}])
        rates = recombination.RecombinationRates(tables, default_rate=1)
        runs = rates._break_rates(1, 1, 20, {})
        assert [b for left, right, _ in runs for b in range(left, right)] == list(range(1, 20))
        expected = [rates.rate(1, b) for b in range(1, 20)]
        assert [rate for left, right, rate in runs for _ in range(left, right)] == expected


class TestFlagLineageEnds:
    def test_needs_nonoverlapping_iedges(self):
        tables = gigl.Tables()
        tables.nodes.add_row(1)
        tables.nodes.add_row(0)
        for _ in range(2):
            tables.iedges.add_row(1, 0, child_left=0, child_right=10, parent_left=0, parent_right=10)
        with pytest.raises(ValueError, match="IEDGES_FOR_CHILD_NONOVERLAPPING"):
            recombination.flag_lineage_ends(tables)

    def test_roots(self):
        # The root (0) has no parent; the samples (1 and 2) have one at every position
        tables = two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)])
        assert recombination.flag_lineage_ends(tables).tolist() == [0]
        assert tables.nodes[0].flags & gigl.NODE_HAS_RECOMBINATION_RATE
        assert not tables.nodes[1].flags & gigl.NODE_HAS_RECOMBINATION_RATE

    def test_partial_root(self):
        # u (1) has a parent for its positions 0-9, but not for 10-14 (known from a
        # mutation), so lineages can end at it
        tables = two_samples([(0, 10, 0, 10)], [(0, 20, 0, 20)])
        tables.mutations.add_row(1, 14, "A")
        assert recombination.flag_lineage_ends(tables).tolist() == [0, 1]

    def test_flags_kept(self):
        # The other flags of a node are kept, and flagging again changes nothing
        tables = two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)])
        recombination.flag_lineage_ends(tables)
        expected = tables.nodes.flags.copy()
        assert recombination.flag_lineage_ends(tables).tolist() == [0]
        assert np.array_equal(tables.nodes.flags, expected)
        assert tables.nodes[1].flags & gigl.NODE_IS_SAMPLE


def sampled_with_rates(tables, rates, n, **kwargs):
    rng = np.random.default_rng(1)
    params = {"u_length": 20, "v_length": 20, "min_chain_length": 10, "max_gap": 5, "rates": rates, **kwargs}
    return [recombination.sample_crossover(tables, 1, 2, rng, **params) for _ in range(n)]


class TestCrossoversWithRates:
    def test_none_where_cold(self):
        tables = with_map(two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)]), [cold_middle()])
        rates = recombination.RecombinationRates(tables, default_rate=1)
        # Breaks 6-10 are after the cold bases 5-9, and the chain through them is 20 long
        expected = {(b, b) for b in range(1, 20) if not 6 <= b <= 10}
        assert set(sampled_with_rates(tables, rates, 500)) == expected

    @pytest.mark.parametrize("max_tries", [100, 0])
    def test_chains_cut_where_cold(self, max_tries):
        # Cut at the cold bases 5-9, the chain before them (bases 0-5) is shorter than 10,
        # so only breaks 11-19 are allowed, when chosen from all the allowed crossovers
        # (after max_tries), and when sampling with chains_cut_by_zero_rate
        tables = with_map(two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)]), [cold_middle()])
        rates = recombination.RecombinationRates(tables, default_rate=1)
        breaks = sampled_with_rates(tables, rates, 500, max_tries=max_tries, chains_cut_by_zero_rate=True)
        assert set(breaks) == {(b, b) for b in range(11, 20)}

    @pytest.mark.parametrize("seed", range(4))
    def test_chains_cut_same_as_listing(self, seed):
        # With chains_cut_by_zero_rate, sampling allows the same breaks as
        # allowed_crossovers with rates: here with two cold regions of the root, and u
        # without the root's bases 20-21, so a gap in the homology
        map_ = {"position": [0, 12, 15, 30, 31, 38], "rate": [1, 0, 2, 0, 1]}
        tables = with_map(two_samples([(0, 20, 0, 20), (20, 36, 22, 38)], [(0, 38, 0, 38)]), [map_])
        rates = recombination.RecombinationRates(tables, default_rate=1)
        params = {"min_chain_length": 8, "max_gap": 3}
        allowed = recombination.allowed_crossovers(tables, 1, 2, rates=rates, **params)
        expected = {
            (b, b + offset) for left, right, offset in allowed for b in range(left + 1, right) if rates.rate(1, b) > 0
        }
        rng = np.random.default_rng(seed)
        sampled = {
            recombination.sample_crossover(
                tables, 1, 2, rng, u_length=36, v_length=38, rates=rates, chains_cut_by_zero_rate=True, **params
            )
            for _ in range(2000)
        }
        assert sampled == expected

    @pytest.mark.parametrize("max_tries", [100, 0])
    def test_in_proportion_to_rates(self, max_tries):
        # Breaks 1-10 have rate 1, and 11-19 rate 9, so 81 / 91 of the crossovers are in them
        map_ = {"position": [0, 10, 20], "rate": [1, 9]}
        tables = with_map(two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)]), [map_])
        rates = recombination.RecombinationRates(tables, default_rate=1)
        breaks = sampled_with_rates(tables, rates, 2000, max_tries=max_tries)
        assert 0.86 < np.mean([u_break >= 11 for u_break, _ in breaks]) < 0.92

    def test_after_max_tries_chains_through_cold(self):
        # Cut at the cold regions, every chain is shorter than 10, but chains through them
        # (as sampling measures them by default) are 20 long: so after max_tries, a break
        # with a non-zero rate (1-5 or 11-15) is still found
        map_ = {"position": [0, 5, 10, 15, 20], "rate": [1e-6, 0, 1e-6, 0]}
        tables = with_map(two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)]), [map_])
        rates = recombination.RecombinationRates(tables, default_rate=1)
        breaks = set(sampled_with_rates(tables, rates, 200, max_tries=0))
        assert breaks == {(b, b) for b in [*range(1, 6), *range(11, 16)]}
        # Unless chains are cut
        assert set(sampled_with_rates(tables, rates, 3, max_tries=0, chains_cut_by_zero_rate=True)) == {None}

    def test_every_rate_zero(self):
        # Including the default rate: no crossover, after max_tries too
        tables = with_map(two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)]), [0])
        rates = recombination.RecombinationRates(tables, default_rate=0)
        assert rates.max_rate == 0
        assert sampled_with_rates(tables, rates, 3, max_tries=0) == [None] * 3

    def test_huge_rates(self):
        # Weights are relative to the highest rate, so don't overflow
        tables = with_map(two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)]), [1e308])
        rates = recombination.RecombinationRates(tables, default_rate=1)
        rng = np.random.default_rng(1)
        assert recombination.random_crossover([(0, 20, 0)], rng, rates=rates, u=1) is not None

    def test_chains_cut_across_a_gap(self):
        # u has its own map, with base 4 cold, and is homologous to v at 0-3 and 8-9 (its
        # 4-7 have no parent). The chain through break 9 jumps the gap to 0-3 unless cut at
        # break 5, which is further from break 9 than min_chain_length
        tables = gigl.Tables()
        tables.nodes.add_row(1)
        cold = {"recombination_rate": [{"position": [0, 4, 5, 10], "rate": [1, 0, 1]}]}
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE | gigl.NODE_HAS_RECOMBINATION_RATE, metadata=cold)
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE | gigl.NODE_HAS_RECOMBINATION_RATE)
        for left, right in ((0, 4), (8, 10)):
            tables.iedges.add_row(1, 0, child_left=left, child_right=right, parent_left=left, parent_right=right)
        tables.iedges.add_row(2, 0, child_left=0, child_right=10, parent_left=0, parent_right=10)
        tables.nodes[0] = tables.nodes[0]._replace(flags=gigl.NODE_HAS_RECOMBINATION_RATE)
        tables.sort()
        tables.validate()
        rates = recombination.RecombinationRates(tables, default_rate=1)
        params = {"min_chain_length": 3, "max_gap": 4, "rates": rates}
        assert recombination.allowed_crossovers(tables, 1, 2, **params) == [(0, 4, 0)]
        rng = np.random.default_rng(1)
        sampled = {
            recombination.sample_crossover(
                tables, 1, 2, rng, u_length=10, v_length=10, chains_cut_by_zero_rate=True, **params
            )
            for _ in range(500)
        }
        assert sampled == {(b, b) for b in range(1, 4)}

    def test_nowhere_with_a_rate(self):
        tables = with_map(two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)]), [0])
        rates = recombination.RecombinationRates(tables, default_rate=1)
        assert sampled_with_rates(tables, rates, 3) == [None] * 3

    def test_random_crossover_needs_the_genome(self):
        tables = with_map(two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)]), [1])
        rates = recombination.RecombinationRates(tables, default_rate=1)
        with pytest.raises(ValueError, match="genome u is needed"):
            recombination.random_crossover([(0, 20, 0)], np.random.default_rng(1), rates=rates)
