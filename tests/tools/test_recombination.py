"""
Tests for giglib.tools.recombination: the rules for placing crossovers using homology
"""

import numpy as np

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
        assert sampled(tables, min_chain_length=24) == {None}
        assert sampled(tables, min_chain_length=20, max_gap=2) == {None}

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

    def test_chain_too_short(self):
        tables = two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)])
        assert sampled(tables, min_chain_length=21) == {None}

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
            excluded = {"u_excluded": sim._loci_intervals(u), "v_excluded": sim._loci_intervals(v)}
            allowed_breaks = all_breaks(recombination.allowed_crossovers(tables, u, v, **params, **excluded))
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
                    **excluded,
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
