import collections
import json

import numpy as np
import pytest
import tskit

import giglib
from giglib.tools import annotations, homology, indels, recombination
from giglib.tools.simulation import crossovers
from giglib.tools.simulation.indels_backward import add_indels
from giglib.tools.simulation.microsatellites_backward import microsatellites_tree_sequence, sim_microsatellites_backward
from giglib.tools.simulation.microsatellites_forward import DTWF_microsatellite_sim, Loci, microsatellite_loci
from giglib.tools.simulation.no_recombination import DTWF_no_recombination_sim
from giglib.tools.simulation.one_break_inversions import DTWF_one_break_no_rec_inversions_slow_sim
from giglib.tools.simulation.single_origin import sim_single_origin
from giglib.tools.simulation.transposable_elements import (
    POOL,
    TE_MARK,
    competent_copies,
    element_pieces,
    merge_pieces,
    remove_positions,
    unmarked_copies,
    whole_copies,
)
from giglib.tools.simulation.transposable_elements_forward import DTWF_TE_mark_sim, DTWF_TE_sim
from tests.gigutil import homologous_positions, two_samples

INVERTED_CHILD_FLAG = 1 << 17


# Tests for the simulators in giglib.tools.simulation
class tskit_DTWF_simulator:
    """
    A simple tree sequence simulator class, for testing against the equivalent
    GIG simulator. This is a simplified version of the tskit tutorial:
    https://tskit.dev/tutorials/forward_sims.html
    """

    # For visualising unsimplified tree sequences, it helps to flag all nodes as samples
    default_node_flags = tskit.NODE_IS_SAMPLE

    def make_diploid(self, time, parent_individuals=None) -> tuple[int, tuple[int, int]]:
        """
        Make an individual and its diploid genomes by adding to tables, returning IDs.
        Specifying parent_individuals is optional but stores the pedigree stored.
        """
        individual_id = self.tables.individuals.add_row(parents=parent_individuals)
        return individual_id, (
            self.tables.nodes.add_row(time=time, flags=self.default_node_flags, individual=individual_id),
            self.tables.nodes.add_row(time=time, flags=self.default_node_flags, individual=individual_id),
        )

    def new_population(self, time, prev_pop, recombination_rate=0, seq_len=None) -> dict[int, tuple[int, int]]:
        """
        if seq_len is specified, use this as the expected sequence length of the
        parents of the new population, otherwise take from the parent.sequence_length
        """
        pop = {}  # fill with individual_ID: (maternal_genome_ID, paternal_genome_ID)

        # Cache the list of individual IDs in the previous population, for efficiency
        prev_individuals = np.array([i for i in prev_pop.keys()], dtype=np.int32)

        # 1. Pick individual parent ID pairs at random, `replace=True` allows selfing
        mum_dad_arr = self.random.choice(prev_individuals, (len(prev_pop), 2), replace=True)

        for mum_and_dad in mum_dad_arr:
            # 2. Get 1 new individual ID + 2 new node IDs
            child_id, child_genomes = self.make_diploid(time, mum_and_dad)
            pop[child_id] = child_genomes  # store the genome IDs
            # 3. Add inheritance paths to both child genomes
            for child_genome, parent_individual in zip(child_genomes, mum_and_dad):
                parent_genomes = prev_pop[parent_individual]
                self.add_inheritance_paths(child_genome, parent_genomes)
        return pop

    def add_inheritance_paths(self, child, parent_nodes):
        edges = self.tables.edges
        L = self.tables.sequence_length
        random_pos = self.random.integers(L)
        rnd = self.random.integers(4)
        break_to_right_of_position = rnd & 1
        breakpt = random_pos + break_to_right_of_position

        if rnd & 2:  # Use 2nd bit to randomly choose 1st or 2nd parent node
            # We need to randomise the order of parent nodes to avoid
            # all children of this parent having the same genome to left / right
            lft_parent, rgt_parent = parent_nodes
        else:
            rgt_parent, lft_parent = parent_nodes

        if breakpt > 0:
            edges.add_row(left=0, right=breakpt, child=child, parent=lft_parent)
        if breakpt < L:
            edges.add_row(left=breakpt, right=L, child=child, parent=rgt_parent)

    def initialise_population(self, time, size) -> dict[int, tuple[int, int]]:
        # The founders' common ancestor, as in the GIG simulator, whose default homology root is at
        # time +inf (so compare with its tree sequence with infinite_time=time + 1)
        root = self.tables.nodes.add_row(time=time + 1)
        pop = dict(self.make_diploid(time) for _ in range(size))
        for genomes in pop.values():
            for u in genomes:
                self.tables.edges.add_row(left=0, right=self.tables.sequence_length, child=u, parent=root)
        return pop

    def __init__(self, sequence_length):
        self.tables = tskit.TableCollection(sequence_length=sequence_length)
        self.tables.time_units = "generations"  # optional, but helpful when plotting

    def run(self, num_diploids, gens, random_seed=None):
        self.random = np.random.default_rng(random_seed)
        pop = self.initialise_population(gens, num_diploids)
        while gens > 0:
            gens = gens - 1
            pop = self.new_population(gens, pop)
        # make sure only nodes at time 0 are samples
        self.tables.nodes.flags = np.where(self.tables.nodes.time == 0, tskit.NODE_IS_SAMPLE, 0).astype(
            self.tables.nodes.flags.dtype
        )
        self.tables.sort()
        return self.tables.tree_sequence()


# MAIN TESTS BELOW


class TestSimpleSims:
    def test_no_recomb_sim(self):
        gens = 10
        simulator = DTWF_no_recombination_sim()
        gig = simulator.run(num_diploids=10, seq_lens=[100], gens=gens, random_seed=1)
        assert len(np.unique(gig.tables.nodes.time)) == gens + 1
        assert len(gig.iedges) > 0

    def test_variable_population_size(self):
        gens = 2
        simulator = DTWF_no_recombination_sim()
        gig = simulator.run(num_diploids=(2, 10, 20), seq_lens=[100], gens=gens, random_seed=1)
        times, counts = np.unique(gig.tables.nodes.time, return_counts=True)
        assert np.array_equal(times, [0, 1, 2])
        assert np.array_equal(counts, [40, 20, 4])
        assert len(gig.individuals) == 2 + 10 + 20

    def test_multi_chromosomes(self):
        gens = 2
        simulator = DTWF_no_recombination_sim()
        gig = simulator.run(num_diploids=(2, 10, 20), seq_lens=[100, 50], gens=gens, random_seed=1)
        gig = gig.trim_to_ancestry()
        for u in gig.tables.sample_nodes():
            assert set(gig.chromosomes(u)) == {0, 1}
            assert gig.sequence_length(u, chromosome=0) == gig.max_pos(u, chromosome=0) == 100
            assert gig.sequence_length(u, chromosome=1) == gig.max_pos(u, chromosome=1) == 50
            assert gig.sequence_length(u, chromosome=2) == 0
            assert gig.max_pos(u, chromosome=2) is None

    def test_run_more(self):
        simulator = DTWF_no_recombination_sim()
        gens = 2
        gig = simulator.run(num_diploids=2, seq_lens=[100], gens=gens, random_seed=1)
        assert len(np.unique(gig.tables.nodes.time)) == gens + 1
        new_gens = 3
        gig = simulator.run_more(num_diploids=4, gens=new_gens, random_seed=1)
        assert len(np.unique(gig.tables.nodes.time)) == gens + new_gens + 1

    def test_only_the_last_generation_are_samples(self):
        # As in the other simulators, after run and after run_more
        simulator = DTWF_no_recombination_sim()
        gig = simulator.run(num_diploids=3, seq_lens=[100], gens=2, random_seed=1)
        assert set(gig.tables.nodes.time[gig.sample_nodes().ids]) == {0}
        assert len(gig.sample_nodes()) == 6
        gig = simulator.run_more(num_diploids=4, gens=1, random_seed=1)
        assert set(gig.tables.nodes.time[gig.sample_nodes().ids]) == {0}
        assert len(gig.sample_nodes()) == 8

    def test_chromosomes_given_out_of_order(self):
        # Each genome's iedges are added in order of chromosome, so are valid as they are added
        simulator = DTWF_no_recombination_sim()
        gig = simulator.run(2, {1: 100, 0: 50}, 3, random_seed=1)
        for u in gig.sample_nodes(time=0).ids:
            assert gig.sequence_length(u, chromosome=0) == 50
            assert gig.sequence_length(u, chromosome=1) == 100


class TestDTWF_one_break_no_rec_inversions_slow:
    default_gens = 5
    seq_lens = (531,)
    inversion = tskit.Interval(100, 200)

    simulator = None
    ts = None  # only used to extract a tree sequence from subfunctions

    def test_plain_sim(self):
        gens = self.default_gens
        self.simulator = DTWF_one_break_no_rec_inversions_slow_sim()
        gig = self.simulator.run(num_diploids=10, seq_lens=self.seq_lens, gens=gens, random_seed=1)
        # The generations, and the founders' common ancestor (the default homology root) at time +inf
        assert len(np.unique(gig.tables.nodes.time)) == gens + 2
        assert gig.nodes[self.simulator.default_homology_root].time == np.inf
        assert len(gig.iedges) > 0
        ts = gig.to_tree_sequence(infinite_time=gens + 1)
        assert ts.num_samples == len(gig.tables.sample_nodes())
        assert ts.num_trees > 1
        assert ts.at_index(0).num_edges > 0

    def test_run_more(self):
        gens = self.default_gens
        self.simulator = DTWF_one_break_no_rec_inversions_slow_sim()
        gig = self.simulator.run(num_diploids=10, seq_lens=self.seq_lens, gens=gens, random_seed=1)
        new_gens = 2
        gig = self.simulator.run_more(num_diploids=(4, 2), gens=new_gens, random_seed=1)
        times, counts = np.unique(gig.tables.nodes.time, return_counts=True)
        assert len(times) == gens + new_gens + 2  # including the default homology root, at time +inf
        assert times[0] == 0
        assert counts[0] == 4  # 2 * 2
        assert times[1] == 1
        assert counts[1] == 8  # 4 * 2
        assert times[2] == 2
        assert counts[2] == 20

    @pytest.mark.parametrize("seed", [123, 321])
    def test_vs_tskit_implementation(self, seed):
        # The tskit_DTWF_simulator should produce identical results to the GIG simulator:
        # without duplications, the homology between two parents is sorted by position, so
        # the breakpoints are chosen in the same way. This relies on both drawing random
        # numbers in the same order, so if the GIG simulator changes how it chooses
        # breakpoints (e.g. by rejection sampling, issue 102), change the tskit one to match.
        gens = self.default_gens
        self.simulator = DTWF_one_break_no_rec_inversions_slow_sim()
        ts_simulator = tskit_DTWF_simulator(sequence_length=self.seq_lens[0])
        gig = self.simulator.run(7, self.seq_lens, gens=gens, random_seed=seed)
        ts = ts_simulator.run(7, gens=gens, random_seed=seed)
        ts.tables.assert_equals(gig.to_tree_sequence(infinite_time=gens + 1).tables, ignore_provenance=True)
        assert ts.num_trees > 0

        # also test that trimming to the samples' ancestry is tskit's simplify with keep_unary
        ts = ts.simplify(keep_unary=True, filter_individuals=False, filter_nodes=False)
        gig = gig.trim_to_ancestry()
        ts.tables.assert_equals(gig.to_tree_sequence(infinite_time=gens + 1).tables, ignore_provenance=True)

    def test_tandem_duplication(self):
        """
        Insert a large tandem duplication into a few genomes, then carry on simulating.
        Nothing stops crossovers between different copies of the duplicated region, so
        unequal crossing-over changes the number of copies (from issue #100). However
        many copies a genome has, its length must be the original length plus a whole
        number of duplicated regions.
        """
        length, dup_left, dup_right = 531, 50, 500  # positions 50-500 are duplicated
        simulator = DTWF_one_break_no_rec_inversions_slow_sim()
        simulator.run(num_diploids=10, seq_lens=[length], gens=1, random_seed=2)
        # Replace the iedges of 5 genomes in the last generation with those of a tandem
        # duplication of their (first) parent's genome: the parent's positions up to
        # dup_right, then a copy of dup_left onwards
        tables = simulator.tables
        duplicated = [int(u) for u in np.where(tables.nodes.time == 0)[0][:5]]
        new_tables = tables.copy()
        new_tables.iedges.clear()
        for ie in tables.iedges:
            if ie.child not in duplicated:
                new_tables.iedges.add_row(**ie._asdict())
        for u in duplicated:
            parent = next(ie.parent for ie in tables.iedges if ie.child == u)
            new_tables.iedges.add_row(u, parent, child_right=dup_right)
            new_tables.iedges.add_row(
                u,
                parent,
                child_left=dup_right,
                child_right=length + dup_right - dup_left,
                parent_left=dup_left,
                parent_right=length,
            )
        new_tables.sort()
        new_tables.validate()
        simulator.tables = new_tables

        gig = simulator.run_more(num_diploids=20, gens=20, random_seed=2)
        dup_length = dup_right - dup_left
        num_copies = []
        for u in gig.sample_nodes(time=0).ids:
            extra = gig.sequence_length(u) - length
            assert extra % dup_length == 0
            num_copies.append(1 + extra // dup_length)
        # With this seed, genomes with one and with two copies remain (other seeds may lose
        # the duplication by drift)
        assert set(num_copies) == {1, 2}, "the random seed doesn't suit this test"

    def test_inversion(self):
        """
        Run a simulation in which a single inversion is introduced then the
        population explodes so that the inversion is not lost.
        Note that this routine can be called directly e.g.
            from tests.tools.test_simulation import TestDTWF_one_break_no_rec_inversions_slow

            cls = TestDTWF_one_break_no_rec_inversions_slow()
            cls.test_inversion()
            print(cls.ts)
        """
        final_pop_size = 100
        self.simulator = DTWF_one_break_no_rec_inversions_slow_sim(
            initial_sizes={
                "nodes": 2 * final_pop_size * self.default_gens,
                "edges": 2 * final_pop_size * self.default_gens * 2,
                "individuals": final_pop_size * self.default_gens,
            },
        )

        self.simulator.run(
            num_diploids=2,
            seq_lens=self.seq_lens,
            gens=1,
            random_seed=123,
            further_node_flags=np.array([[INVERTED_CHILD_FLAG, 0], [0, 0]], dtype=np.int32),
        )
        # Insert an inversion by editing the tables
        tables = self.simulator.tables
        times, inverses = np.unique(tables.nodes.time, return_inverse=True)
        assert len(times) == 3  # also includes the default homology root
        first_gen = np.where(inverses == np.where([times == 1])[0])[0]
        second_gen = np.where(inverses == np.where([times == 0])[0])[0]
        assert len(first_gen) == 4  # haploid genomes
        assert len(second_gen) == 4  # haploid genomes
        # Edit the existing iedges to create an inversion
        # on a single iedge
        new_tables = tables.copy()
        new_tables.iedges.clear()
        inverted_child_id = np.where(tables.nodes.flags == INVERTED_CHILD_FLAG)[0]
        assert len(inverted_child_id) == 1
        inverted_child_id = inverted_child_id[0]
        assert inverted_child_id in second_gen
        for ie in tables.iedges:
            if ie.child == inverted_child_id and ie.child_left == 0:
                assert ie.parent_left == 0
                assert ie.child_right == ie.parent_right
                # The inversion is inserted into this iedge, so it must cover it. This holds
                # for this seed (if the simulator draws its breakpoints differently, pick a
                # seed for which it does)
                assert ie.child_right > self.inversion.right, "the random seed doesn't suit this test"

                new_tables.iedges.add_row(
                    inverted_child_id,
                    ie.parent,
                    child_right=self.inversion.left,
                )
                new_tables.iedges.add_row(
                    inverted_child_id,
                    ie.parent,
                    child_left=self.inversion.left,
                    child_right=self.inversion.right,
                    parent_left=self.inversion.right,
                    parent_right=self.inversion.left,
                )
                new_tables.iedges.add_row(
                    inverted_child_id,
                    ie.parent,
                    child_left=self.inversion.right,
                    child_right=ie.child_right,
                    parent_left=self.inversion.right,
                    parent_right=ie.parent_right,
                )
            else:
                new_tables.iedges.add_row(**ie._asdict())
        new_tables.sort()
        new_tables.validate()
        self.simulator.tables = new_tables
        # Check it gives a valid gig
        gig = self.simulator.tables.copy().graph()
        num_inversions = 0
        for ie in gig.iedges:
            if ie.is_inversion():
                num_inversions += 1
                assert ie.child_left == self.inversion.left
                assert ie.child_right == self.inversion.right
                assert ie.child == inverted_child_id
            else:
                assert ie.child_left == ie.parent_left
                assert ie.child_right == ie.parent_right
        assert num_inversions == 1

        # Can progress the simulation
        gig = self.simulator.run_more(
            num_diploids=final_pop_size,
            gens=self.default_gens - 1,
            random_seed=1,
        )
        # The output keeps the default homology root, so has the same nodes as the simulation
        assert len(gig.nodes) == len(self.simulator.tables.nodes)
        assert len(gig.sample_nodes()) == 100 * 2
        # check we still have a single inversion in the ancestry (not lost by drift)
        num_inversions = 0
        for ie in self.simulator.tables.graph().iedges:
            if ie.is_inversion():
                num_inversions += 1
                assert ie.child == inverted_child_id
            else:
                assert ie.child_left == ie.parent_left
                assert ie.child_right == ie.parent_right

        assert num_inversions == 1

        # Check we can turn the decapitated gig tables into a tree sequence
        # (as long as this isn't simplified, decapitation should remove the only SV)
        # (at the founders' time: the default homology root, at time +inf, is older)
        times = gig.tables.nodes.time
        founder_time = times[np.isfinite(times)].max()
        tables = gig.tables.copy()
        node_map = tables.decapitate(time=founder_time)
        decapitated_gig = tables.graph()
        # check that decapitation has removed the inversion
        for ie in decapitated_gig.iedges:
            assert ie.child != node_map[inverted_child_id]
            assert not ie.is_inversion()
            assert decapitated_gig.nodes[ie.child].time + 1 == decapitated_gig.nodes[ie.parent].time
            assert ie.child_left == ie.parent_left
            assert ie.child_right == ie.parent_right
        new_gig = decapitated_gig.trim_to_ancestry()
        ts = new_gig.to_tree_sequence()
        # check trimming has had an effect
        assert len(new_gig.iedges) != len(decapitated_gig.iedges)
        assert new_gig.nodes[node_map[inverted_child_id]]
        self.ts = ts  # also store in the class
        assert ts.max_time == new_gig.max_time
        assert ts.max_time < founder_time
        inversion_above_node = np.where(ts.nodes_flags == INVERTED_CHILD_FLAG)[0]
        assert len(inversion_above_node) == 1
        inversion_samples = list(ts.at(150).samples(inversion_above_node[0]))
        non_inversion_samples = np.zeros(ts.num_nodes, dtype=bool)
        non_inversion_samples[ts.samples()] = True
        non_inversion_samples[inversion_samples] = False
        non_inversion_samples = np.where(non_inversion_samples)[0]

        # the average divergence between samples with the inversion and without
        # should be maxed out within the inversion site but not elsewhere
        max_divergence = ts.max_time * 2
        breaks = list(ts.breakpoints())
        assert len(breaks) > 40
        sample_sets = [inversion_samples, non_inversion_samples]
        divergence = ts.divergence(sample_sets, mode="branch", windows="trees")
        # check av divergence at LHS and RHS of inversion definitely lower than max
        # it won't be much lower though, because we have rather few generations
        # relative to the population size
        assert np.all(divergence[:10] < max_divergence * 0.999)
        assert np.all(divergence[-10:] < max_divergence * 0.999)
        for left, right, val in zip(breaks[:-1], breaks[1:], divergence):
            if right > self.inversion.left and left < self.inversion.right:
                assert np.isclose(val, max_divergence)
        windows = [0, self.inversion.left, self.inversion.right, ts.sequence_length]
        divergence = ts.divergence(sample_sets, mode="branch", windows=windows)
        assert divergence[0] < max_divergence * 0.999
        assert np.isclose(divergence[1], max_divergence)
        assert divergence[2] < max_divergence * 0.999

    def test_multi_chromosomes(self):
        gens = 10
        simulator = DTWF_one_break_no_rec_inversions_slow_sim()
        # a few rounds of tiny population sizes, so that we get coalescence
        simulator.run(num_diploids=(2, 2, 2), seq_lens=[100, 50, 200], random_seed=1)
        gig = simulator.run_more(num_diploids=10, gens=gens, random_seed=1)
        gig = gig.trim_to_ancestry()
        # No recombinations between chromosomes in this simulation: check there is no
        # homology between chromosomes
        s1 = gig.tables.sample_nodes()[0]
        s2 = gig.tables.sample_nodes()[1]
        for chromA in gig.chromosomes(s1):
            for chromB in gig.chromosomes(s2):
                if chromA != chromB:
                    assert len(gig.find_homology(s1, s2, u_chromosome=chromA, v_chromosome=chromB)) == 0
                else:
                    assert len(gig.find_homology(s1, s2, u_chromosome=chromA, v_chromosome=chromB)) > 0


class TestSegments:
    # A child genome as [parent, parent_start, length, reversed, chromosome] segments: 0 to 10
    # of node 5, then 30 to 40 of chromosome 1 of node 6, reversed (so the child's position 10
    # is 39)
    def segments(self):
        return [[5, 0, 10, False, 0], [6, 30, 10, True, 1]]

    def test_source(self):
        assert crossovers.segment_source(self.segments(), 3) == (5, 3, 0)
        assert crossovers.segment_source(self.segments(), 10) == (6, 39, 1)
        assert crossovers.segment_source(self.segments(), 12) == (6, 37, 1)
        with pytest.raises(ValueError, match="beyond the end"):
            crossovers.segment_source(self.segments(), 20)

    def test_split(self):
        segments = self.segments()
        assert crossovers.split_segments(segments, 4) == 1
        assert crossovers.split_segments(segments, 13) == 3
        assert segments == [[5, 0, 4, False, 0], [5, 4, 6, False, 0], [6, 37, 3, True, 1], [6, 30, 7, True, 1]]
        assert crossovers.split_segments(segments, 10) == 2  # already a boundary
        assert crossovers.split_segments(segments, 20) == 4  # the end
        with pytest.raises(ValueError, match="beyond the end"):
            crossovers.split_segments(segments, 21)

    def test_split_keeps_sources(self):
        segments = self.segments()
        before = [crossovers.segment_source(segments, x) for x in range(20)]
        for x in (3, 12, 17):
            crossovers.split_segments(segments, x)
        assert [crossovers.segment_source(segments, x) for x in range(20)] == before

    def test_copy(self):
        segments = self.segments()
        assert crossovers.copy_segments(segments, 8, 12) == [[5, 8, 2, False, 0], [6, 38, 2, True, 1]]
        reversed_copy = crossovers.copy_segments(segments, 8, 12, reverse=True)
        assert reversed_copy == [[6, 38, 2, False, 1], [5, 8, 2, True, 0]]
        sources = [crossovers.segment_source(reversed_copy, x) for x in range(4)]
        assert sources == [(6, 38, 1), (6, 39, 1), (5, 9, 0), (5, 8, 0)]

    def test_merge(self):
        merged = crossovers.merge_segments(
            [
                [5, 0, 4, False, 0],
                [5, 4, 6, False, 0],
                [6, 37, 3, True, 0],
                [6, 30, 7, True, 0],
                [6, 30, 5, False, 0],
                [6, 35, 5, False, 1],
            ]
        )
        assert merged == [
            [5, 0, 10, False, 0],
            [6, 30, 10, True, 0],
            [6, 30, 5, False, 0],  # (a different orientation)
            [6, 35, 5, False, 1],  # (a different chromosome)
        ]

    def test_iedges(self):
        assert crossovers.segment_iedges(self.segments(), chromosome=1) == [
            {
                "parent": 5,
                "child_left": 0,
                "child_right": 10,
                "parent_left": 0,
                "parent_right": 10,
                "child_chromosome": 1,
                "parent_chromosome": 0,
            },
            {
                "parent": 6,
                "child_left": 10,
                "child_right": 20,
                "parent_left": 40,
                "parent_right": 30,
                "child_chromosome": 1,
                "parent_chromosome": 1,
            },
        ]


class TestCrossoverSim:
    def test_one_crossover_per_meiosis(self):
        sim = crossovers.DTWF_crossover_sim(min_chain_length=10, max_gap=0)
        gig = sim.run(num_diploids=5, seq_lens=[100], gens=4, random_seed=1)
        # Every genome keeps the founders' length, and inherits from at most two parents
        for u in sim.pop.values():
            for genome in u:
                assert gig.max_pos_as_child(genome) == 100
                assert len({iedge.parent for iedge in gig.iedges_for_child(genome)}) <= 2

    def test_several_chromosomes(self):
        sim = crossovers.DTWF_crossover_sim(min_chain_length=10, max_gap=0)
        gig = sim.run(num_diploids=5, seq_lens=[100, 60, 80], gens=4, random_seed=1)
        # Every genome keeps the founders' chromosomes and lengths, and each chromosome is
        # inherited from the same chromosome of at most two parents
        for nodes in sim.pop.values():
            for genome in nodes:
                assert gig.tables.iedges.chromosomes_as_child(genome) == (0, 1, 2)
                for chromosome, length in enumerate([100, 60, 80]):
                    assert gig.max_pos_as_child(genome, chromosome=chromosome) == length
                    iedges = [e for e in gig.iedges_for_child(genome) if e.child_chromosome == chromosome]
                    assert all(e.parent_chromosome == chromosome for e in iedges)
                    assert len({e.parent for e in iedges}) <= 2

    def test_chromosomes_in_any_order(self):
        # The founders' iedges are added in order of chromosome, whatever the order given
        sim = crossovers.DTWF_crossover_sim(min_chain_length=10, max_gap=0)
        gig = sim.run(num_diploids=3, seq_lens={1: 100, 0: 50}, gens=2, random_seed=1)
        for nodes in sim.pop.values():
            for genome in nodes:
                assert gig.max_pos_as_child(genome, chromosome=0) == 50
                assert gig.max_pos_as_child(genome, chromosome=1) == 100

    def test_parents_must_have_the_same_chromosomes(self):
        sim = crossovers.DTWF_crossover_sim(min_chain_length=10, max_gap=0)
        sim.run(num_diploids=2, seq_lens=[100], gens=0, random_seed=1)
        u, v = sim.pop[0]
        sim.tables.iedges.add_row(v, u, child_right=10, child_chromosome=1, parent_chromosome=0)
        with pytest.raises(ValueError, match="must have the same chromosomes"):
            sim.chromosomes((u, v))

    def test_independent_assortment(self):
        # The genome of the parent that gives the start of chromosome 0 is, independently,
        # the same as or the other than the one that gives the start of chromosome 1
        sim = crossovers.DTWF_crossover_sim(min_chain_length=10, max_gap=0)
        gig = sim.run(num_diploids=50, seq_lens=[100, 100], gens=1, random_seed=1)
        same = []
        for nodes in sim.pop.values():
            for genome in nodes:
                starts = {e.child_chromosome: e.parent for e in gig.iedges_for_child(genome) if e.child_left == 0}
                same.append(starts[0] == starts[1])
        assert 30 < sum(same) < 70  # of 100 (half, if independent)

    def test_TE_sims_single_chromosome(self):
        sim = DTWF_TE_sim(10, [20], transposition_rate=0, mutation_rate=0, min_chain_length=10, max_gap=0)
        with pytest.raises(ValueError, match="single chromosome"):
            sim.run(num_diploids=5, seq_lens=[100, 50], gens=1, random_seed=1)


class TestMicrosatelliteSim:
    """
    Microsatellites change the lengths of genomes, so homology between parents is broken
    into blocks, which crossovers must chain across (see issue 202)
    """

    loci = ((20, 2, 5), (70, 3, 4), (120, 2, 6))

    def simulate(
        self, *, loci=None, mutation_rate=0.2, max_gap=20, min_chain_length=100, gens=8, seed=1, require_crossover=False
    ):
        sim = DTWF_microsatellite_sim(
            self.loci if loci is None else loci,
            mutation_rate=mutation_rate,
            min_chain_length=min_chain_length,
            max_gap=max_gap,
            require_crossover=require_crossover,
        )
        gig = sim.run(num_diploids=5, seq_lens=[200], gens=gens, random_seed=seed)
        return sim, gig

    def test_lengths_change_only_at_microsatellites(self):
        sim, gig = self.simulate()
        lengths = set()
        for u in gig.sample_nodes().ids:
            # The founders' loci are those given, in order along the genome
            founder = sorted(self.loci)
            changes = [unit * (num - founder_num) for (_, unit, num), (_, _, founder_num) in zip(sim.loci[u], founder)]
            assert gig.sequence_length(u) == 200 + sum(changes)
            lengths.add(gig.sequence_length(u))
        assert len(lengths) > 1  # the microsatellites have mutated

    def test_either_genome_is_focal(self, monkeypatch):
        # Crossover rules aren't symmetrical in the parent's two genomes, so neither is
        # always the focal one. An individual's maternal genome has the smaller node ID
        focal_is_maternal = []
        find_crossover = DTWF_microsatellite_sim.find_crossover

        def recorded(sim, focal_parent, other_parent, rng, chromosome):
            focal_is_maternal.append(focal_parent < other_parent)
            return find_crossover(sim, focal_parent, other_parent, rng, chromosome)

        monkeypatch.setattr(DTWF_microsatellite_sim, "find_crossover", recorded)
        self.simulate()
        assert set(focal_is_maternal) == {True, False}

    def test_crossovers_continue(self):
        # Every child has a crossover (inheriting from both parents), however much the
        # parents' microsatellites differ
        sim, _ = self.simulate()
        parents = {}
        for ie in sim.tables.iedges:
            parents.setdefault(ie.child, set()).add(ie.parent)
        children = [u for u, ps in parents.items() if sim.default_homology_root not in ps]
        assert len(children) > 0
        assert all(len(parents[u]) == 2 for u in children)

    def test_dense_microsatellites_need_chains(self):
        # With a microsatellite every 20 positions, no single block is long enough for a
        # crossover once the parents' microsatellites differ, but chains are
        loci = [(x, 2, 3) for x in range(5, 200, 20)]
        self.simulate(loci=loci, max_gap=10)
        with pytest.raises(ValueError, match="No place for a crossover"):
            self.simulate(loci=loci, max_gap=0, require_crossover=True)

    def test_no_place_for_a_crossover(self):
        # Without chains, there is often no place for a crossover, and a child then
        # inherits one of its parent's genomes whole
        loci = [(x, 2, 3) for x in range(5, 200, 20)]
        sim, gig = self.simulate(loci=loci, max_gap=0)
        parents = {}
        for ie in sim.tables.iedges:
            parents.setdefault(ie.child, set()).add(ie.parent)
        children = [u for u, ps in parents.items() if sim.default_homology_root not in ps]
        assert any(len(parents[u]) == 1 for u in children)

    def test_no_mutations(self):
        _, gig = self.simulate(mutation_rate=0)
        assert {gig.sequence_length(u) for u in gig.sample_nodes().ids} == {200}

    def test_crossovers_in_microsatellites(self):
        # A microsatellite covers 180 of the 200 positions, and crossovers are allowed in it
        _, gig = self.simulate(loci=[(10, 1, 180)], mutation_rate=0, gens=20)
        assert any(10 < ie.child_left < 190 for ie in gig.iedges if ie.child_left > 0)

    @pytest.mark.parametrize("seed", range(4))
    def test_loci_match_the_graph(self, seed):
        # Each position of each recorded locus traces up to the same locus of the founders'
        # common ancestor, in the same phase of its repeat unit, and the positions either
        # side of it don't: so the record matches the graph, even where crossovers have
        # fallen in microsatellites (possibly unequal ones, changing their numbers of units)
        loci = ((20, 2, 5), (70, 3, 4), (120, 1, 30))
        sim, gig = self.simulate(loci=loci, min_chain_length=20, gens=10, seed=seed)
        founder = sorted(loci)
        for u in gig.sample_nodes(time=0).ids:
            for (start, unit, num), (founder_start, _, founder_num) in zip(sim.loci[u], founder):
                for x in range(start - 1, start + unit * num + 1):
                    root = gig.tables.lineage(u, x)[-1]
                    in_founder_locus = founder_start <= root.position < founder_start + unit * founder_num
                    assert in_founder_locus == (start <= x < start + unit * num)
                    if in_founder_locus:
                        assert (x - start) % unit == (root.position - founder_start) % unit

    def test_breaks_are_inside_the_genome(self):
        # With genomes of 2 positions, the only break strictly inside them is between
        # the two, so every child gets one position from each genome of its parent
        sim = DTWF_microsatellite_sim([], mutation_rate=0, min_chain_length=1, max_gap=0)
        gig = sim.run(num_diploids=3, seq_lens=[2], gens=5, random_seed=1)
        for u in gig.nodes:
            if u.time < 5:
                iedges = gig.iedges_for_child(u)
                assert [(ie.child_left, ie.child_right) for ie in iedges] == [(0, 1), (1, 2)]
                assert iedges[0].parent != iedges[1].parent

    def simulate_with_centromere(self, *, centromere=(200, 10, 10), centromere_rate=0.5, gens=8, seed=1, **kwargs):
        # A centromere of 10 units of 10 positions, at 200-300 of genomes of 400
        sim = DTWF_microsatellite_sim(
            self.loci,
            mutation_rate=0.2,
            min_chain_length=100,
            max_gap=20,
            centromere=centromere,
            centromere_rate=centromere_rate,
            centromere_mean_units=3,
            **kwargs,
        )
        gig = sim.run(num_diploids=5, seq_lens=[400], gens=gens, random_seed=seed)
        return sim, gig

    def test_lengths_change_only_at_microsatellites_and_the_centromere(self):
        sim, gig = self.simulate_with_centromere()
        centromere_sizes = set()
        for u in gig.sample_nodes().ids:
            founder = sorted([*self.loci, (200, 10, 10)])  # the centromere is last
            changes = [unit * (num - founder_num) for (_, unit, num), (_, _, founder_num) in zip(sim.loci[u], founder)]
            assert gig.sequence_length(u) == 400 + sum(changes)
            centromere_sizes.add(sim.loci[u][-1][2])
        assert len(centromere_sizes) > 1  # the centromere has changed

    def simulate_with_centromere_history(self, gens=8):
        # One generation at a time, keeping each generation's loci (the simulator only
        # keeps the current generation's)
        sim, _ = self.simulate_with_centromere(gens=1)
        history = dict(sim.loci)
        for _ in range(gens - 1):
            sim.run_more(num_diploids=5, gens=1)
            history.update(sim.loci)
        return sim, history

    def test_only_the_current_generation_is_kept(self):
        sim, gig = self.simulate_with_centromere()
        assert set(sim.loci) == set(gig.sample_nodes(time=0).ids)

    def test_centromere_changes_by_several_units(self):
        # The size of each child's centromere, compared with that of the parent it came from
        sim, history = self.simulate_with_centromere_history()
        steps = set()
        for child, loci in history.items():
            start, unit, num = loci[-1]
            for ie in sim.tables.iedges:
                if ie.child == child and ie.child_left <= start < ie.child_right and ie.parent in history:
                    steps.add(abs(num - history[ie.parent][-1][2]))
        assert max(steps) > 1

    def test_no_crossovers_in_the_centromere(self):
        sim, history = self.simulate_with_centromere_history()
        for child, loci in history.items():
            start, unit, num = loci[-1]
            centromere_parents = {
                ie.parent
                for ie in sim.tables.iedges
                if ie.child == child and ie.child_left < start + unit * num and ie.child_right > start
            }
            assert len(centromere_parents) <= 1

    def test_founders_centromere_units_are_all_homologous(self):
        # Each of the 10 units of one founder's centromere is homologous to each of the 10
        # of another's (through the default homology root), as well as the arms either side
        sim = DTWF_microsatellite_sim(
            [(20, 2, 5)], mutation_rate=0, min_chain_length=100, max_gap=20, centromere=(200, 10, 10)
        )
        sim.run(num_diploids=2, seq_lens=[400], gens=1, random_seed=1)
        u, v = [n for n, node in enumerate(sim.tables.nodes) if node.time == 1][:2]  # two founders
        homology = sim.tables.find_homology(u, v)
        in_centromere = [h for h in homology if 200 <= h.u.left < 300]
        assert len(in_centromere) == 10 * 10
        assert len(homology) == 10 * 10 + 2

    def test_centromere_before_the_microsatellites(self):
        # The loci are kept in order along the genome, wherever the centromere is
        sim, gig = self.simulate_with_centromere(centromere=(0, 2, 5))
        for u in gig.sample_nodes().ids:
            starts = [start for start, _, _ in sim.loci[u]]
            assert starts == sorted(starts)
            assert sim.loci[u][0][:2] == (0, 2)  # the centromere is first

    def test_centromere_overlapping_a_microsatellite(self):
        with pytest.raises(ValueError, match="must not overlap"):
            DTWF_microsatellite_sim(self.loci, mutation_rate=0, min_chain_length=1, max_gap=0, centromere=(25, 2, 5))

    @pytest.mark.parametrize("centromere", [(200, 10, 0), (200, 0, 10)])
    def test_centromere_with_no_units(self, centromere):
        with pytest.raises(ValueError, match="at least one unit"):
            DTWF_microsatellite_sim([], mutation_rate=0, min_chain_length=1, max_gap=0, centromere=centromere)

    def test_centromere_mean_units(self):
        with pytest.raises(ValueError, match="at least 1"):
            DTWF_microsatellite_sim([], mutation_rate=0, min_chain_length=1, max_gap=0, centromere_mean_units=0.5)

    def test_overlapping_loci(self):
        with pytest.raises(ValueError, match="must not overlap"):
            DTWF_microsatellite_sim([(10, 2, 5), (15, 2, 5)], mutation_rate=0, min_chain_length=1, max_gap=0)

    def test_loci_before_the_sequence(self):
        with pytest.raises(ValueError, match="within the sequence"):
            DTWF_microsatellite_sim([(-5, 2, 5)], mutation_rate=0, min_chain_length=1, max_gap=0)

    def test_loci_beyond_the_sequence(self):
        sim = DTWF_microsatellite_sim([(195, 2, 5)], mutation_rate=0, min_chain_length=1, max_gap=0)
        with pytest.raises(ValueError, match="within the sequence"):
            sim.run(num_diploids=2, seq_lens=[200], gens=1, random_seed=1)

    def test_centromere_rate_on_the_default_homology_root(self):
        # Every unit of the centromere is a copy of the default homology root's 200-209, which has the
        # centromere's rate, and the default homology root's other positions the default rate (1)
        sim, gig = self.simulate_with_centromere(gens=1, centromere_recombination_rate=0.5)
        root = gig.nodes[sim.default_homology_root]
        assert root.flags & giglib.NODE_HAS_RECOMBINATION_RATE
        assert root.metadata["recombination_rate"] == [{"position": [0, 200, 210, 400], "rate": [1, 0.5, 1]}]

    @pytest.mark.parametrize("sample_crossovers", [False, True])
    def test_crossovers_in_the_centromere(self, sample_crossovers):
        # With a rate in the centromere, some children inherit it from both parents, and
        # each centromere unit still traces to the default homology root's unit, in phase. The arrays
        # change only by unequal crossovers, so stay long enough for crossovers to be seen
        sim, gig = self.simulate_with_centromere(
            centromere_rate=0, centromere_recombination_rate=1, sample_crossovers=sample_crossovers, gens=10
        )
        cut = 0
        for u in gig.sample_nodes().ids:
            start, unit, num = sim.loci[u][-1]
            parents = {
                ie.parent
                for ie in gig.iedges_for_child(u)
                if ie.child_left < start + unit * num and ie.child_right > start
            }
            cut += len(parents) > 1
            for x in range(start - 1, start + unit * num + 1):
                root = gig.tables.lineage(u, x)[-1]
                assert (200 <= root.position < 210) == (start <= x < start + unit * num)
                if start <= x < start + unit * num:
                    assert (x - start) % unit == root.position - 200
        assert cut > 0


class TestMicrosatellitesBackward:
    """
    Microsatellites laid on a genealogy simulated with msprime (see issue 202)
    """

    loci = ((200, "AT"), (500, "CAG"), (800, "GATA"))

    def simulate(self, seed=1, **kwargs):
        params = {"max_units": 10, "population_size": 1e4, "recombination_rate": 1e-6, "mutation_rate": 1e-4}
        params.update(kwargs)
        return sim_microsatellites_backward(10, 1000, self.loci, random_seed=seed, **params)

    def repeats(self, gig, u):
        # The known bases of a genome are its microsatellites, in order
        bases = "".join(c for c in gig.haplotype(u) if c != "N")
        counts = []
        for _, motif in self.loci:
            n = 0
            while bases.startswith(motif):
                bases, n = bases[len(motif) :], n + 1
            counts.append(n)
        assert bases == ""
        return counts

    def test_lengths_change_only_at_microsatellites(self):
        gig = self.simulate()
        lengths = set()
        for u in gig.sample_nodes().ids:
            counts = self.repeats(gig, u)
            assert all(1 <= n <= 10 for n in counts)
            # (each locus is a single position in the sequence simulated by msprime)
            expected = 1000 - len(self.loci) + sum(len(motif) * n for (_, motif), n in zip(self.loci, counts))
            assert gig.sequence_length(u) == expected
            lengths.add(expected)
        assert len(lengths) > 1

    def test_chains_span_the_genome(self):
        # The homology between two samples is one chain, across the microsatellites
        gig = self.simulate()
        u, v = gig.sample_nodes().ids[:2]
        chains = homology.chains(homology.homology_blocks(gig.tables, u, v), max_gap=4 * 10)
        shortest = min(gig.sequence_length(u), gig.sequence_length(v))
        assert homology.chain_length(chains[0]) > shortest - 4 * 10 * len(self.loci)

    def test_reproducible(self):
        assert self.simulate(seed=3).tables.equals(self.simulate(seed=3).tables, ignore_timestamps=True)

    def test_no_mutations(self):
        # Each locus still has its ancestral number of repeats, the same in every sample
        gig = self.simulate(mutation_rate=0)
        counts = {tuple(self.repeats(gig, u)) for u in gig.sample_nodes().ids}
        assert len(counts) == 1
        (counts,) = counts
        assert all(1 <= n <= 10 for n in counts)
        expected = 1000 - len(self.loci) + sum(len(motif) * n for (_, motif), n in zip(self.loci, counts))
        assert {gig.sequence_length(u) for u in gig.sample_nodes().ids} == {expected}

    def test_max_units_one(self):
        # With at most one repeat, a microsatellite can't vary
        with pytest.raises(ValueError, match="max_units must be at least 2"):
            sim_microsatellites_backward(
                2, 1000, self.loci, max_units=1, population_size=100, recombination_rate=0, mutation_rate=0
            )

    @pytest.mark.parametrize("loci", [[(200, "AT"), (200, "CA")], [(1000, "AT")], [(-1, "AT")]])
    def test_bad_loci(self, loci):
        with pytest.raises(ValueError, match="distinct, and within the sequence"):
            sim_microsatellites_backward(
                2, 1000, loci, max_units=5, population_size=100, recombination_rate=0, mutation_rate=0
            )

    def tree_sequence(self, seed=1):
        return microsatellites_tree_sequence(
            10,
            1000,
            self.loci,
            max_units=10,
            population_size=1e4,
            recombination_rate=1e-6,
            mutation_rate=1e-3,
            random_seed=seed,
        )

    def test_continued_forward(self):
        # A population simulated backward, continued forward: microsatellites still change
        # only in length, and the founders' ancestry is kept
        ts = self.tree_sequence()
        gig = indels.from_tree_sequence(ts, microsatellites=dict(self.loci))
        sim = DTWF_microsatellite_sim([], mutation_rate=0.2, min_chain_length=100, max_gap=40)
        result = sim.run_from_tree_sequence(ts, dict(self.loci), 5, random_seed=1)
        assert len(result.nodes) == len(gig.nodes) + 5 * len(gig.sample_nodes())
        # The founders are the tree sequence's individuals, with their haplotypes (and so
        # their mutations) unchanged
        assert len(result.individuals) == ts.num_individuals + 5 * ts.num_individuals
        for u in gig.sample_nodes().ids:
            assert result.nodes[u].individual == ts.node(u).individual
            assert result.haplotype(u) == gig.haplotype(u)
        # The founders' microsatellites are where the simulation has them (as converted,
        # before any generations, as the simulation only keeps the current generation's)
        converter = DTWF_microsatellite_sim([], mutation_rate=0.2, min_chain_length=100, max_gap=40)
        converter.run_from_tree_sequence(ts, dict(self.loci), 0)
        for u in gig.sample_nodes().ids:
            assert [n for _, _, n in converter.loci[u]] == self.repeats(gig, u)
            for (start, unit, n), (_, motif) in zip(converter.loci[u], self.loci):
                assert gig.haplotype(u)[start : start + unit * n] == motif * n
        for u in result.sample_nodes().ids:
            expected = 1000 - len(self.loci) + sum(unit * n for _, unit, n in sim.loci[u])
            assert result.sequence_length(u) == expected
            # The descendants have the founders' repeat bases at their microsatellites
            for (start, unit, n), (_, motif) in zip(sim.loci[u], self.loci):
                assert result.haplotype(u)[start : start + unit * n] == motif * n
        # Every child of the forward simulation inherits from both genomes of its parent
        times = result.tables.nodes.time
        children = [u for u in range(len(result.nodes)) if times[u] < 5]
        assert all(len({ie.parent for ie in result.iedges_for_child(u)}) == 2 for u in children)

    def test_continued_forward_for_no_generations(self):
        # The result is the converted tree sequence, with the same haplotypes
        ts = self.tree_sequence()
        gig = indels.from_tree_sequence(ts, microsatellites=dict(self.loci))
        sim = DTWF_microsatellite_sim([], mutation_rate=0.2, min_chain_length=100, max_gap=40)
        result = sim.run_from_tree_sequence(ts, dict(self.loci), 0, random_seed=1)
        assert len(result.nodes) == len(gig.nodes)
        assert len(result.mutations) == len(gig.mutations) > 0
        for u in gig.sample_nodes().ids:
            assert result.haplotype(u) == gig.haplotype(u)

    def test_continued_forward_with_an_indel(self):
        # Founder 0 also has a deletion of 3 positions at 300, between the first and second
        # microsatellites: the second and third are 3 positions earlier in its genome
        tables = self.tree_sequence().dump_tables()
        site = tables.sites.add_row(position=300, ancestral_state="NNNN")
        tables.mutations.add_row(site=site, node=0, derived_state="N---")
        tables.sort()
        ts = tables.tree_sequence()
        sim = DTWF_microsatellite_sim([], mutation_rate=0.2, min_chain_length=100, max_gap=40)
        sim.run_from_tree_sequence(ts, dict(self.loci), 0)  # (the founders' loci)
        gig = indels.from_tree_sequence(ts, microsatellites=dict(self.loci))
        for u in gig.sample_nodes().ids:
            for (start, unit, n), (_, motif) in zip(sim.loci[u], self.loci):
                assert gig.haplotype(u)[start : start + unit * n] == motif * n
        expected = 1000 - len(self.loci) + sum(unit * n for _, unit, n in sim.loci[0]) - 3
        assert gig.sequence_length(0) == expected

    def test_continued_from_a_graph(self):
        # Converting once, and continuing the GIG, is the same as continuing the tree sequence
        ts = self.tree_sequence()
        params = {"mutation_rate": 0.2, "min_chain_length": 100, "max_gap": 40}
        converter = DTWF_microsatellite_sim([], **params)
        founders = converter.run_from_tree_sequence(ts, dict(self.loci), 0)
        loci = converter.loci.subset(founders.sample_nodes().ids)
        from_graph = DTWF_microsatellite_sim([], **params).run_from_graph(founders, 5, loci=loci, random_seed=1)
        from_ts = DTWF_microsatellite_sim([], **params).run_from_tree_sequence(ts, dict(self.loci), 5, random_seed=1)
        assert from_graph.tables.equals(from_ts.tables, ignore_provenance=True)

    def test_continued_from_a_simulation(self):
        # The output of a forward simulation, continued with the loci of its last generation
        sim = DTWF_microsatellite_sim([], mutation_rate=0.2, min_chain_length=100, max_gap=40)
        gig = sim.run_from_tree_sequence(self.tree_sequence(), dict(self.loci), 3, random_seed=1)
        last = [int(u) for u in gig.sample_nodes(time=0).ids]
        more = DTWF_microsatellite_sim([], mutation_rate=0.2, min_chain_length=100, max_gap=40)
        result = more.run_from_graph(gig, 2, loci=sim.loci.subset(last), random_seed=1)
        assert len(result.nodes) == len(gig.nodes) + 2 * len(last)
        for u in result.sample_nodes(time=0).ids:
            expected = 1000 - len(self.loci) + sum(unit * n for _, unit, n in more.loci[u])
            assert result.sequence_length(u) == expected

    centromere = (650, 5, 10)  # 10 units of 5 positions, at position 650 of the tree sequence

    def simulate_with_centromere(self, gens, **kwargs):
        sim = DTWF_microsatellite_sim(
            [],
            mutation_rate=0.2,
            min_chain_length=100,
            max_gap=40,
            centromere=self.centromere,
            centromere_rate=0.5,
            centromere_mean_units=2,
            **kwargs,
        )
        gig = sim.run_from_tree_sequence(self.tree_sequence(), dict(self.loci), gens, random_seed=1)
        return sim, gig

    def test_centromere_in_the_founders(self):
        # Every founder has the same centromere, after the second microsatellite (500), and
        # its 10 units are copies of a single unit, of its own repeat ancestor
        sim, gig = self.simulate_with_centromere(0)
        assert sim.loci.centromere == 2
        for u in gig.sample_nodes().ids:
            start, unit, num = sim.loci[u][2]
            assert (unit, num) == (5, 10)
            assert gig.haplotype(u)[start : start + 50] == "N" * 50
        repeat_ancestor = len(gig.nodes) - 2  # the repeat ancestors are last, in order
        assert gig.nodes[repeat_ancestor].time == np.inf
        assert gig.nodes[repeat_ancestor].metadata["microsatellites"][0]["unit_length"] == 5
        assert len([ie for ie in gig.iedges if ie.parent == repeat_ancestor]) == 10

    def test_centromere_continued_forward(self):
        # The centromere changes size, and never has a crossover in it
        sim, gig = self.simulate_with_centromere(5)
        sizes = set()
        for u in gig.sample_nodes(time=0).ids:
            start, unit, num = sim.loci[u][2]
            sizes.add(num)
            parents = {
                ie.parent
                for ie in gig.iedges_for_child(u)
                if ie.child_left < start + unit * num and ie.child_right > start
            }
            assert len(parents) == 1
        assert len(sizes) > 1

    @pytest.mark.parametrize("simplify", [{"simplify_interval": 2}, {"full_simplify_interval": 1}])
    def test_centromere_rate_continued_forward(self, simplify):
        # From a tree sequence, the centromere's units trace to its repeat ancestor, which
        # has its rate, and every lineage ends at a map node, including after simplifying
        # (which keeps the nodes where lineages end, so the map nodes)
        sim, gig = self.simulate_with_centromere(5, centromere_recombination_rate=1, **simplify)
        (ancestor,) = (
            gig.nodes[a.node] for a in annotations.anchored(gig, "microsatellites") if a.info["position"] == 650
        )
        assert ancestor.flags & giglib.NODE_HAS_RECOMBINATION_RATE
        assert ancestor.metadata["recombination_rate"] == [{"position": [0, 5], "rate": [1]}]
        cut = 0
        for u in gig.sample_nodes(time=0).ids:
            start, unit, num = sim.loci[u][2]
            parents = {
                ie.parent
                for ie in gig.iedges_for_child(u)
                if ie.child_left < start + unit * num and ie.child_right > start
            }
            cut += len(parents) > 1
        assert cut > 0

    def test_centromere_continued_from_a_graph(self):
        # sim.loci says which locus is the centromere, so continuing from the converted
        # founders is the same as continuing from the tree sequence
        converter, founders = self.simulate_with_centromere(0)
        loci = converter.loci.subset(founders.sample_nodes().ids)
        assert loci.centromere == 2
        params = {"mutation_rate": 0.2, "min_chain_length": 100, "max_gap": 40, "centromere_rate": 0.5}
        params["centromere_mean_units"] = 2
        from_graph = DTWF_microsatellite_sim([], **params).run_from_graph(founders, 5, loci=loci, random_seed=1)
        _, from_ts = self.simulate_with_centromere(5)
        assert from_graph.tables.equals(from_ts.tables, ignore_provenance=True)

    def test_centromere_rate_from_the_graph(self):
        # Continuing a GIG uses its maps, not the constructor's rate
        converter, founders = self.simulate_with_centromere(0, centromere_recombination_rate=1)
        loci = converter.loci.subset(founders.sample_nodes().ids)
        sim = DTWF_microsatellite_sim([], mutation_rate=0.2, min_chain_length=100, max_gap=40)
        gig = sim.run_from_graph(founders, 2, loci=loci, random_seed=1)
        (ancestor,) = (
            gig.nodes[a.node] for a in annotations.anchored(gig, "microsatellites") if a.info["position"] == 650
        )
        assert ancestor.metadata["recombination_rate"] == [{"position": [0, 5], "rate": [1]}]

    def test_map_on_a_node_with_a_parent(self):
        # Simplification could bypass such a node, so its map isn't supported
        converter, founders = self.simulate_with_centromere(0)
        loci = converter.loci.subset(founders.sample_nodes().ids)
        tables = founders.dump_tables()
        u = int(founders.sample_nodes().ids[0])
        row = tables.nodes[u]
        flags = row.flags | giglib.NODE_HAS_RECOMBINATION_RATE
        tables.nodes[u] = row._replace(flags=flags, metadata={"recombination_rate": [0.5]})
        sim = DTWF_microsatellite_sim([], mutation_rate=0.2, min_chain_length=100, max_gap=40)
        with pytest.raises(ValueError, match="maps are only supported on roots"):
            sim.run_from_graph(tables.graph(), 1, loci=loci, random_seed=1)

    def test_lineage_end_not_a_map_node(self):
        # A lineage that ends at a node that isn't a map node (e.g. lost by an edit) is an error
        converter, founders = self.simulate_with_centromere(0)
        loci = converter.loci.subset(founders.sample_nodes().ids)
        tables = founders.dump_tables()
        for u in np.flatnonzero(np.isfinite(tables.nodes.time)).tolist():
            row = tables.nodes[u]
            tables.nodes[u] = row._replace(flags=row.flags & ~giglib.NODE_HAS_RECOMBINATION_RATE)
        sim = DTWF_microsatellite_sim([], mutation_rate=0.2, min_chain_length=100, max_gap=40)
        with pytest.raises(ValueError, match="isn't a map node"):
            sim.run_from_graph(tables.graph(), 2, loci=loci, random_seed=1)

    def test_centromere_converted_twice(self):
        # Continuing a GIG doesn't change the centromere given to the constructor, so the
        # same simulator converts the tree sequence again in the same way
        sim, first = self.simulate_with_centromere(0)
        second = sim.run_from_tree_sequence(self.tree_sequence(), dict(self.loci), 0, random_seed=1)
        assert second.tables.equals(first.tables, ignore_timestamps=True)
        assert sim.loci.centromere == 2

    def test_centromere_not_recorded_as_a_microsatellite(self):
        # The run is recorded with the microsatellites given, which can be given again
        _, gig = self.simulate_with_centromere(0)
        parameters = json.loads(gig.provenances[-1].record)["parameters"]
        assert parameters["microsatellites"] == {str(position): motif for position, motif in self.loci}

    @pytest.mark.parametrize("position", [200, 650.5, 1000])
    def test_bad_centromere_position(self, position):
        # At a microsatellite, not an integer, or beyond the sequence
        sim = DTWF_microsatellite_sim(
            [], mutation_rate=0, min_chain_length=100, max_gap=40, centromere=(position, 5, 10)
        )
        with pytest.raises(ValueError, match="centromere's position"):
            sim.run_from_tree_sequence(self.tree_sequence(), dict(self.loci), 0)

    def test_continued_from_a_graph_needs_loci(self):
        # The loci must be a Loci, which has the same unit lengths for every genome
        sim = DTWF_microsatellite_sim([], mutation_rate=0, min_chain_length=100, max_gap=40)
        gig = sim.run_from_tree_sequence(self.tree_sequence(), dict(self.loci), 0)
        loci = {u: sim.loci[u] for u in gig.sample_nodes().ids}
        with pytest.raises(TypeError, match="must be a Loci"):
            sim.run_from_graph(gig, 1, loci=loci)

    def test_continued_from_a_graph_needs_a_unit_at_each_microsatellite(self):
        # e.g. a founder with missing data at a microsatellite (no units) can't be continued
        sim = DTWF_microsatellite_sim([], mutation_rate=0, min_chain_length=100, max_gap=40)
        gig = sim.run_from_tree_sequence(self.tree_sequence(), dict(self.loci), 0)
        loci = sim.loci.subset(gig.sample_nodes().ids)
        arrays = {u: loci.arrays(u) for u in loci}
        starts, num_units = arrays[0]
        arrays[0] = (starts, np.concatenate(([0], num_units[1:])))
        with pytest.raises(ValueError, match="at least one unit"):
            sim.run_from_graph(gig, 1, loci=Loci(loci.unit_lengths, arrays))

    def test_continued_from_a_graph_needs_founders_at_time_0(self):
        sim = DTWF_microsatellite_sim([], mutation_rate=0, min_chain_length=100, max_gap=40)
        gig = sim.run_from_tree_sequence(self.tree_sequence(), dict(self.loci), 0)
        loci = sim.loci.subset(gig.sample_nodes().ids)
        tables = gig.dump_tables()
        tables.change_times(10)  # the founders are now at time 10
        with pytest.raises(ValueError, match="at time 0"):
            sim.run_from_graph(tables.graph(), 1, loci=loci)
        with pytest.raises(ValueError, match="at least one founder"):
            sim.run_from_graph(gig, 1, loci=loci.subset([]))

    def test_continued_from_a_graph_needs_the_same_chromosomes(self):
        sim = DTWF_microsatellite_sim([], mutation_rate=0, min_chain_length=100, max_gap=40)
        gig = sim.run_from_tree_sequence(self.tree_sequence(), dict(self.loci), 0)
        founders = [int(u) for u in gig.sample_nodes().ids]
        tables = gig.dump_tables()
        root = tables.nodes.add_row(1e6)
        tables.iedges.add_row(founders[0], root, child_right=10, child_chromosome=1, parent_chromosome=1)
        tables.sort()
        with pytest.raises(ValueError, match="all have the same chromosomes"):
            sim.run_from_graph(tables.graph(), 1, loci=sim.loci.subset(founders))

    def test_continued_forward_needs_pairs(self):
        ts = self.tree_sequence().simplify(samples=[0, 1, 2])
        sim = DTWF_microsatellite_sim([], mutation_rate=0, min_chain_length=100, max_gap=40)
        with pytest.raises(ValueError, match="two genomes of an individual"):
            sim.run_from_tree_sequence(ts, dict(self.loci), 1)


# For the single-origin simulator with crossovers: selection makes genomes long enough for
# chains of homology in which to place crossovers
CROSSOVER_PARAMS = {
    "duplication_rate": 0.05,
    "deletion_rate": 0.02,
    "mean_length": 5,
    "target_length": 60,
    "fitness_width": 20,
    "recombination_rate": 0.5,
    "min_chain_length": 10,
    "max_gap": 5,
}


def last_generation_haplotypes(sim, gig):
    # The haplotypes of the last generation, in the order of the simulation's population
    return [gig.haplotype(u) for nodes in sim.pop.values() for u in nodes]


def last_generation_homology(sim, gig):
    # The homology between the first genome of the last generation and each of the others,
    # as homologous positions with the time of their MRCA (node times, unlike node IDs, are
    # kept by simplifying), so that a wrong parent or a wrong remap would change it
    genomes = [u for nodes in sim.pop.values() for u in nodes]
    times = gig.tables.nodes.time
    return [
        {(x, y, times[mrca], z) for x, y, mrca, z in homologous_positions(gig.find_homology(genomes[0], v))}
        for v in genomes[1:]
    ]


class TestMicrosatelliteLoci:
    """
    The loci of the current genomes, worked out from the GIG alone (microsatellite_loci),
    equal the simulator's cache of them (sim.loci), so a saved GIG is enough to resume
    """

    params = (("mutation_rate", 0.2), ("min_chain_length", 100), ("max_gap", 30))
    centromere_params = (("centromere_rate", 0.5), ("centromere_mean_units", 2), ("centromere_recombination_rate", 0.5))

    def current(self, sim):
        return [u for nodes in sim.pop.values() for u in nodes]

    def assert_rebuilt(self, sim, gig):
        current = self.current(sim)
        rebuilt = microsatellite_loci(gig, current)
        assert {u: rebuilt[u] for u in current} == {u: sim.loci[u] for u in current}
        assert rebuilt.centromere == sim.loci.centromere

    @pytest.mark.parametrize("simplify_interval", [None, 3])
    @pytest.mark.parametrize("seed", [1, 2])
    def test_identical_founders(self, simplify_interval, seed):
        loci = [(x, 2 + x % 3, 4) for x in range(20, 700, 60)]
        sim = DTWF_microsatellite_sim(
            loci,
            centromere=(800, 10, 8),
            **dict(self.params),
            **dict(self.centromere_params),
            simplify_interval=simplify_interval,
            full_simplify_interval=simplify_interval,
        )
        gig = sim.run(num_diploids=5, seq_lens=[1000], gens=12, random_seed=seed)
        self.assert_rebuilt(sim, gig)

    @pytest.mark.parametrize("simplify_interval", [None, 2])
    def test_tree_sequence_founders(self, simplify_interval):
        loci = [(200, "AT"), (500, "CAG")]
        ts = microsatellites_tree_sequence(
            10,
            1000,
            loci,
            max_units=10,
            population_size=1e4,
            recombination_rate=1e-6,
            mutation_rate=1e-3,
            random_seed=1,
        )
        sim = DTWF_microsatellite_sim(
            [],
            centromere=(650, 5, 10),
            **dict(self.params),
            centromere_rate=0.5,
            centromere_mean_units=2,
            simplify_interval=simplify_interval,
            full_simplify_interval=simplify_interval,
        )
        gig = sim.run_from_tree_sequence(ts, dict(loci), 6, random_seed=1)
        self.assert_rebuilt(sim, gig)

    def test_resume_without_loci(self):
        # Resuming from the GIG alone gives the same result as resuming with the cached loci
        sim = DTWF_microsatellite_sim(
            [(20, 2, 5), (70, 3, 4)], centromere=(120, 5, 6), **dict(self.params), **dict(self.centromere_params)
        )
        gig = sim.run(num_diploids=5, seq_lens=[200], gens=4, random_seed=1)
        with_loci = DTWF_microsatellite_sim([], **dict(self.params)).run_from_graph(
            gig, 3, loci=sim.loci.subset(self.current(sim)), random_seed=2
        )
        without_loci = DTWF_microsatellite_sim([], **dict(self.params)).run_from_graph(gig, 3, random_seed=2)
        assert without_loci.tables.equals(with_loci.tables, ignore_provenance=True)

    def test_no_loci(self):
        # A simulation without microsatellites records an empty list of them, so can resume
        sim = DTWF_microsatellite_sim([], **dict(self.params))
        gig = sim.run(num_diploids=3, seq_lens=[100], gens=2, random_seed=1)
        rebuilt = microsatellite_loci(gig, self.current(sim))
        assert all(rebuilt[u] == [] for u in self.current(sim))
        resumed = DTWF_microsatellite_sim([], **dict(self.params)).run_from_graph(gig, 2, random_seed=1)
        assert len(resumed.sample_nodes(time=0)) == 6

    def test_no_loci_recorded(self):
        gig = two_samples([(0, 20, 0, 20)], [(0, 20, 0, 20)]).graph()
        with pytest.raises(ValueError, match="records no features"):
            microsatellite_loci(gig, [1, 2])

    # Three chromosomes, with no loci on chromosome 1
    three_chromosomes = ((0, ((20, 2, 5), (120, 3, 4))), (2, ((10, 2, 6), (60, 2, 3))))

    @pytest.mark.parametrize("simplify_interval", [None, 3])
    def test_several_chromosomes(self, simplify_interval):
        sim = DTWF_microsatellite_sim(
            dict(self.three_chromosomes), simplify_interval=simplify_interval, **dict(self.params)
        )
        gig = sim.run(num_diploids=5, seq_lens=[200, 150, 100], gens=8, random_seed=1)
        assert sim.loci.chromosomes.tolist() == [0, 0, 2, 2]
        self.assert_rebuilt(sim, gig)
        assert microsatellite_loci(gig, self.current(sim)).chromosomes.tolist() == [0, 0, 2, 2]

    def test_several_chromosomes_with_a_centromere(self):
        # The centromere is on chromosome 0, whose map gives it its own rate, and the map
        # gives the other chromosomes the default rate
        sim = DTWF_microsatellite_sim(
            dict(self.three_chromosomes), centromere=(150, 5, 6), **dict(self.params + self.centromere_params)
        )
        gig = sim.run(num_diploids=5, seq_lens=[200, 150, 100], gens=8, random_seed=1)
        assert sim.loci.chromosomes.tolist() == [0, 0, 0, 2, 2]
        assert sim.loci.centromere == 2
        self.assert_rebuilt(sim, gig)

    def test_several_chromosomes_resumed(self):
        sim = DTWF_microsatellite_sim(dict(self.three_chromosomes), **dict(self.params))
        gig = sim.run(num_diploids=5, seq_lens=[200, 150, 100], gens=4, random_seed=1)
        resumed = DTWF_microsatellite_sim([], **dict(self.params))
        gig = resumed.run_from_graph(gig, 4, random_seed=2)
        for u in self.current(resumed):
            assert gig.tables.iedges.chromosomes_as_child(u) == (0, 1, 2)
        self.assert_rebuilt(resumed, gig)

    def test_locus_on_two_chromosomes(self):
        # A locus whose units are inherited onto two chromosomes isn't a locus
        tables = giglib.Tables()
        root = tables.nodes.add_row(np.inf, metadata={"microsatellites": [{"left": 0, "right": 4, "unit_length": 2}]})
        u = tables.nodes.add_row(0, flags=giglib.NODE_IS_SAMPLE)
        tables.iedges.add_row(u, root, child_right=2)
        tables.iedges.add_row(u, root, child_right=2, parent_left=2, parent_right=4, child_chromosome=1)
        with pytest.raises(ValueError, match="on more than one chromosome"):
            microsatellite_loci(tables.graph(), [u])

    def test_a_chromosome_for_each_locus(self):
        with pytest.raises(ValueError, match="a chromosome for each locus"):
            Loci([2, 2], {0: ([20, 40], [5, 3])}, chromosomes=[0])

    def test_resumed_with_a_locus_on_a_missing_chromosome(self):
        sim = DTWF_microsatellite_sim([(20, 2, 5)], **dict(self.params))
        gig = sim.run(num_diploids=3, seq_lens=[200], gens=2, random_seed=1)
        loci = Loci([2, 2], {u: ([20, 10], [5, 3]) for u in self.current(sim)}, chromosomes=[0, 1])
        with pytest.raises(ValueError, match="on a chromosome of the founders"):
            DTWF_microsatellite_sim([], **dict(self.params)).run_from_graph(gig, 1, loci=loci)

    def test_locus_on_a_missing_chromosome(self):
        sim = DTWF_microsatellite_sim({1: [(20, 2, 5)]}, **dict(self.params))
        with pytest.raises(ValueError, match="within the sequence"):
            sim.run(num_diploids=5, seq_lens=[200], gens=1, random_seed=1)


class TestSimplifyingAsItGoes:
    """
    The forward simulators can simplify every few generations (with a horizon at the
    founders), and fully: this doesn't change the last generation, which, with the same
    seed, is the same as without simplifying
    """

    def microsatellite_sim(self, **kwargs):
        # Listing, as sampled crossovers depend on the simplifications (see #335)
        loci = ((20, 2, 5), (70, 3, 4), (120, 2, 6))
        return DTWF_microsatellite_sim(
            loci, mutation_rate=0.2, min_chain_length=100, max_gap=20, sample_crossovers=False, **kwargs
        )

    @pytest.mark.parametrize(
        "intervals", [{"simplify_interval": 3}, {"simplify_interval": 2, "full_simplify_interval": 5}]
    )
    def test_microsatellites(self, intervals):
        plain = self.microsatellite_sim()
        expected = last_generation_haplotypes(plain, plain.run(num_diploids=5, seq_lens=[200], gens=12, random_seed=1))
        plain_gig = plain.output_graph()
        sim = self.microsatellite_sim(**intervals)
        gig = sim.run(num_diploids=5, seq_lens=[200], gens=12, random_seed=1)
        assert last_generation_haplotypes(sim, gig) == expected
        assert last_generation_homology(sim, gig) == last_generation_homology(plain, plain_gig)
        # Only the ancestry of the last generation is kept, and it is the samples
        assert [int(u) for u in gig.sample_nodes().ids] == list(range(10))
        assert len(gig.nodes) < len(plain.tables.nodes)

    def test_inversions(self):
        # (without mutations, the haplotypes only show the genomes' lengths, so the homology
        # is compared too)
        plain = DTWF_one_break_no_rec_inversions_slow_sim()
        plain_gig = plain.run(num_diploids=6, seq_lens=[100], gens=10, random_seed=1)
        sim = DTWF_one_break_no_rec_inversions_slow_sim(simplify_interval=2, full_simplify_interval=6)
        gig = sim.run(num_diploids=6, seq_lens=[100], gens=10, random_seed=1)
        assert last_generation_haplotypes(sim, gig) == last_generation_haplotypes(plain, plain_gig)
        assert last_generation_homology(sim, gig) == last_generation_homology(plain, plain_gig)

    def test_continued_from_a_tree_sequence(self):
        # The founders' ancestry (from msprime) is above the horizon, so is kept by the
        # simplifications with a horizon, and trimmed by the full one at the end
        backward = TestMicrosatellitesBackward()
        ts = backward.tree_sequence()
        loci = dict(backward.loci)
        params = {"mutation_rate": 0.2, "min_chain_length": 100, "max_gap": 40}
        plain = DTWF_microsatellite_sim([], **params)
        expected = last_generation_haplotypes(plain, plain.run_from_tree_sequence(ts, loci, 6, random_seed=1))
        sim = DTWF_microsatellite_sim([], simplify_interval=2, **params)
        gig = sim.run_from_tree_sequence(ts, loci, 6, random_seed=1)
        assert last_generation_haplotypes(sim, gig) == expected
        assert sim.horizon == 6

    @pytest.mark.parametrize("intervals", [{"simplify_interval": 0}, {"full_simplify_interval": 0}])
    def test_bad_intervals(self, intervals):
        with pytest.raises(ValueError, match="at least 1"):
            self.microsatellite_sim(**intervals)


class TestIndelsBackward:
    """
    Small indels laid on a genealogy simulated with msprime (see issue 216)
    """

    loci = ((200, "AT"), (500, "CAG"), (800, "GATA"))

    def genealogy(self):
        import msprime

        return msprime.sim_ancestry(
            10, sequence_length=1000, population_size=1e4, recombination_rate=1e-6, random_seed=1
        )

    def new_sites(self, before, after):
        old = {site.position for site in before.sites()}
        return [site for site in after.sites() if site.position not in old]

    def test_indel_sites(self):
        ts = self.genealogy()
        result = add_indels(ts, 1e-6, max_length=10, random_seed=1)
        sites = self.new_sites(ts, result)
        assert len(sites) > 10
        breakpoints = list(ts.breakpoints())
        previous_end = 0
        for site in sites:
            (mutation,) = site.mutations
            num = len(site.ancestral_state)
            assert 1 <= num <= 10
            assert {site.ancestral_state, mutation.derived_state} == {"N" * num, "-" * num}
            start, end = int(site.position), int(site.position) + num
            assert start >= previous_end  # no overlaps
            assert not any(start < b < end for b in breakpoints)  # within one tree
            assert end <= ts.sequence_length
            previous_end = end

    def test_deletions_and_insertions(self):
        ts = self.genealogy()
        deletions = add_indels(ts, 1e-6, deletion_fraction=1, random_seed=1)
        assert all(set(site.ancestral_state) == {"N"} for site in deletions.sites())
        insertions = add_indels(ts, 1e-6, deletion_fraction=0, random_seed=1)
        assert all(set(site.ancestral_state) == {"-"} for site in insertions.sites())

    def test_no_indels(self):
        ts = self.genealogy()
        assert add_indels(ts, 0, random_seed=1).num_sites == 0

    def test_reproducible(self):
        ts = self.genealogy()
        assert add_indels(ts, 1e-6, random_seed=3).tables == add_indels(ts, 1e-6, random_seed=3).tables

    def test_converted_genomes(self):
        # Each genome of the GIG is its alignment without the gaps
        ts = add_indels(self.genealogy(), 1e-6, random_seed=1)
        gig = indels.from_tree_sequence(ts)
        for u, alignment in zip(ts.samples(), indels.alignments(ts)):
            assert gig.haplotype(u) == alignment.replace("-", "")

    def test_with_microsatellites(self):
        # The microsatellites' sites are kept, and no indel overlaps them
        ts = microsatellites_tree_sequence(
            10, 1000, self.loci, max_units=10, population_size=1e4, recombination_rate=1e-6, mutation_rate=1e-3
        )
        result = add_indels(ts, 1e-6, microsatellites=dict(self.loci), random_seed=1)
        for site in self.new_sites(ts, result):
            assert not any(site.position <= p < site.position + len(site.ancestral_state) for p, _ in self.loci)
        assert {p for p, _ in self.loci} <= {site.position for site in result.sites()}
        sim = DTWF_microsatellite_sim([], mutation_rate=0.2, min_chain_length=100, max_gap=40)
        continued = sim.run_from_tree_sequence(result, dict(self.loci), 3, random_seed=1)
        assert len(continued.sample_nodes(time=0)) == 2 * ts.num_individuals

    def test_next_to_microsatellites(self):
        # A microsatellite occupies a single position, even when its number of repeats has
        # two digits, so indels can start just after it, if it is given as a microsatellite
        tables = self.genealogy().dump_tables()
        positions = range(0, 1000, 10)
        for position in positions:
            tables.sites.add_row(position=position, ancestral_state="10")
        ts = tables.tree_sequence()
        just_after = {p + 1 for p in positions}
        given = self.new_sites(ts, add_indels(ts, 1e-5, microsatellites=positions, random_seed=1))
        assert any(site.position in just_after for site in given)
        assert not any(site.position in positions for site in given)
        not_given = self.new_sites(ts, add_indels(ts, 1e-5, random_seed=1))
        assert not any(site.position in just_after for site in not_given)

    @pytest.mark.parametrize("params", [{"deletion_fraction": 1.5}, {"max_length": 0}])
    def test_bad_parameters(self, params):
        with pytest.raises(ValueError):
            add_indels(self.genealogy(), 1e-6, **params)


class TestSingleOrigin:
    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_events_match_the_graph(self, seed):
        # Each child's recorded events agree with its iedges: a duplication gives two iedges
        # overlapping in one parent, a crossover two parents, and a deletion (or
        # duplication) changes the length by the length of the stretch
        gig = sim_single_origin(
            20,
            60,
            duplication_rate=0.1,
            deletion_rate=0.05,
            mean_length=3,
            recombination_rate=0.5,
            min_chain_length=5,
            max_gap=3,
            random_seed=seed,
        )
        counts = collections.Counter()
        for node in gig.nodes:
            iedges = list(gig.iedges_for_child(node))
            if not iedges:
                assert node.metadata == {}  # the founder
                continue
            events = node.metadata
            counts.update(events.keys())
            parents = {ie.parent for ie in iedges}
            if "crossover" in events and len(parents) == 1:
                # A deletion removed all that came from one of the parents
                assert "deletion" in events
                continue
            assert len(parents) == (2 if "crossover" in events else 1)
            overlapping = any(
                a.parent == b.parent
                and min(a.parent_left, a.parent_right) < max(b.parent_left, b.parent_right)
                and min(b.parent_left, b.parent_right) < max(a.parent_left, a.parent_right)
                for i, a in enumerate(iedges)
                for b in iedges[i + 1 :]
            )
            assert overlapping == ("duplication" in events)
            # The length of the genome the child inherits, before any duplication or deletion:
            # the first parent's before its break, then the second's from its break
            first = iedges[0].parent
            if "crossover" in events:
                first_break, second_break = events["crossover"]
                (second,) = parents - {first}
                inherited = first_break + gig.sequence_length(second) - second_break
            else:
                inherited = gig.sequence_length(first)
            change = events["duplication"][1] if "duplication" in events else 0
            change -= events["deletion"][1] if "deletion" in events else 0
            assert gig.sequence_length(node) == inherited + change
        assert counts["duplication"] > 0
        assert counts["deletion"] > 0
        assert counts["crossover"] > 0

    def test_events_kept_by_simplifying(self):
        gig = sim_single_origin(
            20,
            60,
            duplication_rate=0.1,
            deletion_rate=0.05,
            mean_length=3,
            recombination_rate=0.5,
            min_chain_length=5,
            max_gap=3,
            simplify_interval=10,
            random_seed=1,
        )
        assert all(isinstance(node.metadata, dict) for node in gig.nodes)
        assert any(node.metadata for node in gig.nodes)

    def test_events_can_be_saved(self, tmp_path):
        gig = sim_single_origin(
            10,
            20,
            duplication_rate=0.2,
            deletion_rate=0.1,
            mean_length=3,
            recombination_rate=0.5,
            min_chain_length=3,
            max_gap=3,
            random_seed=1,
        )
        events = [node.metadata for node in gig.nodes]
        assert any(isinstance(e.get("duplication"), list) for e in events)
        gig.dump(tmp_path / "gig.gig")
        assert [node.metadata for node in giglib.load(tmp_path / "gig.gig").nodes] == events

    def test_population_grows_then_stays_the_same_size(self):
        gig = sim_single_origin(10, 8, duplication_rate=0.1, deletion_rate=0.1, random_seed=1)
        times, counts = np.unique(gig.tables.nodes.time, return_counts=True)
        # From the most recent generation (time 0) back to the single genome (time 8)
        assert list(times) == list(range(9))
        assert list(counts) == [10, 10, 10, 10, 10, 8, 4, 2, 1]
        assert len(gig.sample_nodes()) == 10

    def test_no_duplications_or_deletions(self):
        gig = sim_single_origin(5, 10, duplication_rate=0, deletion_rate=0, random_seed=1)
        assert {gig.sequence_length(u) for u in gig.sample_nodes().ids} == {1}

    def test_duplications_only(self):
        # Each duplication adds at least one position, so after 10 generations a genome
        # has at least 11
        gig = sim_single_origin(5, 10, duplication_rate=1, deletion_rate=0, random_seed=1)
        assert min(gig.sequence_length(u) for u in gig.sample_nodes().ids) >= 11

    def test_long_stretches_are_redrawn(self):
        # With very long stretches, a duplication would double every genome if its length
        # were capped at the genome's length (giving 8 positions after 3 generations), but
        # it is redrawn, so the lengths vary
        gig = sim_single_origin(50, 3, duplication_rate=1, deletion_rate=0, mean_length=1000, random_seed=1)
        assert len({gig.sequence_length(u) for u in gig.sample_nodes().ids}) > 1

    def test_deletions_keep_a_position(self):
        gig = sim_single_origin(5, 50, duplication_rate=0.5, deletion_rate=0.5, random_seed=1)
        assert min(gig.sequence_length(u) for u in gig.sample_nodes().ids) >= 1

    def test_every_position_descends_from_the_single_base(self):
        gig = sim_single_origin(5, 30, duplication_rate=0.5, deletion_rate=0.2, mean_length=3, random_seed=1)
        root = 0
        assert gig.nodes[root].time == 30
        for u in gig.sample_nodes().ids:
            # Every position of u is homologous to the root's single position, through the root
            homology = gig.find_homology(root, u)
            assert all(h.u == (0, 1, 0) and h.mrca == root for h in homology)
            assert sum(h.length for h in homology) == gig.sequence_length(u)

    def test_reproducible(self):
        params = {"duplication_rate": 0.2, "deletion_rate": 0.1, "random_seed": 3}
        assert sim_single_origin(5, 20, **params).tables.equals(
            sim_single_origin(5, 20, **params).tables, ignore_timestamps=True
        )

    @pytest.mark.parametrize("target_length", [30, 120])
    def test_selection_holds_lengths_near_the_target(self, target_length):
        gig = sim_single_origin(
            30,
            500,
            duplication_rate=0.05,
            deletion_rate=0.02,
            mean_length=10,
            target_length=target_length,
            fitness_width=10,
            random_seed=1,
        )
        mean_length = np.mean([gig.sequence_length(u) for u in gig.sample_nodes().ids])
        assert abs(mean_length - target_length) < 10

    def test_crossovers(self):
        # Some children have two parents
        gig = sim_single_origin(10, 60, random_seed=1, **CROSSOVER_PARAMS)
        tables = gig.tables
        num_parents = [len({tables.iedges[i].parent for i in tables.iedges.ids_for_child(u)}) for u in gig.nodes.ids]
        assert num_parents.count(2) > 50

    def test_min_chain_fraction_lets_short_genomes_recombine(self):
        # Without selection, genomes stay shorter than min_chain_length, so few children
        # are recombinant, unless chains covering half the shorter parent are allowed
        params = {**CROSSOVER_PARAMS, "target_length": None, "fitness_width": None, "min_chain_length": 50}
        counts = []
        for min_chain_fraction in [None, 0.5]:
            gig = sim_single_origin(10, 60, min_chain_fraction=min_chain_fraction, random_seed=1, **params)
            tables = gig.tables
            parents = [{tables.iedges[i].parent for i in tables.iedges.ids_for_child(u)} for u in gig.nodes.ids]
            counts.append(sum(len(p) == 2 for p in parents))
        assert counts[0] == 0
        assert counts[1] > 10

    def test_second_parent_when_the_others_have_no_weight(self):
        # Two genomes, of lengths 1 and 2: with a target of 2 and very strong selection, the
        # weight of the genome of length 1 is 0, but it must still be the second parent
        # when the other is the first (choosing again until a different parent comes up
        # would never end)
        gig = sim_single_origin(
            2,
            3,
            duplication_rate=0.5,
            deletion_rate=0,
            mean_length=2,
            target_length=2,
            fitness_width=0.01,
            recombination_rate=1,
            min_chain_length=1,
            max_gap=0,
            random_seed=1,
        )
        assert len(gig.sample_nodes()) == 2

    @pytest.mark.parametrize("seed", [1, 2])
    def test_simplifying_periodically_gives_the_same_genomes(self, seed):
        # Simplifying doesn't change the homology between the genomes that are kept, so the
        # crossovers are the same: the result is the same as simplifying once, at the end
        periodically = sim_single_origin(10, 60, simplify_interval=7, random_seed=seed, **CROSSOVER_PARAMS)
        once = sim_single_origin(10, 60, random_seed=seed, **CROSSOVER_PARAMS).simplify()
        assert periodically.tables.equals(once.tables, ignore_provenance=True)

    @pytest.mark.parametrize(
        ("params", "match"),
        [
            ({"recombination_rate": 0.5}, "min_chain_length and a max_gap"),
            ({"recombination_rate": 1.5, "min_chain_length": 10, "max_gap": 5}, "between 0 and 1"),
            ({"simplify_interval": 0}, "at least 1"),
            ({"recombination_rate": 0.5, "min_chain_length": 10, "max_gap": 5, "min_chain_fraction": 0}, "fraction"),
        ],
    )
    def test_bad_recombination_or_simplification(self, params, match):
        with pytest.raises(ValueError, match=match):
            sim_single_origin(5, 20, duplication_rate=0.1, deletion_rate=0.1, **params)

    @pytest.mark.parametrize(
        ("target_length", "fitness_width", "match"),
        [(100, None, "both"), (None, 10, "both"), (100, 0, "positive")],
    )
    def test_bad_selection(self, target_length, fitness_width, match):
        with pytest.raises(ValueError, match=match):
            sim_single_origin(
                5, 20, duplication_rate=0.1, deletion_rate=0.1, target_length=target_length, fitness_width=fitness_width
            )

    def test_rates_too_high(self):
        with pytest.raises(ValueError, match="add up to more than 1"):
            sim_single_origin(5, 20, duplication_rate=0.6, deletion_rate=0.6)

    @pytest.mark.parametrize(("duplication_rate", "deletion_rate"), [(1.2, -0.3), (0.5, float("nan"))])
    def test_rates_not_probabilities(self, duplication_rate, deletion_rate):
        with pytest.raises(ValueError, match="between 0 and 1"):
            sim_single_origin(5, 20, duplication_rate=duplication_rate, deletion_rate=deletion_rate)

    @pytest.mark.parametrize(("population_size", "generations"), [(0, 10), (5, 0)])
    def test_too_small(self, population_size, generations):
        with pytest.raises(ValueError, match="at least 1"):
            sim_single_origin(population_size, generations, duplication_rate=0.1, deletion_rate=0.1)


class TestLoci:
    def example(self):
        # Two loci, with unit lengths 2 and 3, in genomes 4 and 7
        return Loci([2, 3], {4: ([10, 30], [5, 6]), 7: ([10, 26], [3, 6])})

    def test_tuples(self):
        loci = self.example()
        assert loci[4] == [(10, 2, 5), (30, 3, 6)]
        assert loci[7] == [(10, 2, 3), (26, 3, 6)]
        assert sorted(loci) == [4, 7]

    def test_arrays_are_read_only(self):
        starts, num_units = self.example().arrays(4)
        assert starts.tolist() == [10, 30]
        with pytest.raises(ValueError):
            num_units[0] = 1

    def test_subset(self):
        loci = self.example().subset([7])
        assert list(loci) == [7]
        assert loci[7] == [(10, 2, 3), (26, 3, 6)]

    def test_centromere(self):
        loci = Loci([2, 3], {4: ([10, 20], [3, 4])}, centromere=1)
        assert loci.centromere == 1
        assert loci.subset([4]).centromere == 1
        assert Loci([2, 3], {4: ([10, 20], [3, 4])}).centromere is None
        with pytest.raises(ValueError, match="index of one of the loci"):
            Loci([2, 3], {4: ([10, 20], [3, 4])}, centromere=2)

    def test_long_genomes(self):
        # Starts are kept as 32-bit offsets from a shared reference, so can be anywhere
        loci = Loci([2], {4: ([5_000_000_000], [3]), 7: ([5_000_000_010], [4])})
        assert loci[4] == [(5_000_000_000, 2, 3)]
        assert loci[7] == [(5_000_000_010, 2, 4)]

    def test_offsets_must_fit_in_32_bits(self):
        # Genomes whose loci are 5 Gb apart (not just shifted by indels) can't be kept
        with pytest.raises(ValueError, match="32 bits"):
            Loci([2], {4: ([0], [3]), 7: ([5_000_000_000], [3])})

    def test_same_number_of_loci(self):
        with pytest.raises(ValueError, match="same number of loci"):
            Loci([2, 3], {4: ([10], [5])})

    def test_from_a_simulation(self):
        sim = DTWF_microsatellite_sim([(20, 2, 5), (70, 3, 4)], mutation_rate=0.2, min_chain_length=50, max_gap=20)
        gig = sim.run(num_diploids=3, seq_lens=[100], gens=4, random_seed=1)
        last = gig.sample_nodes(time=0).ids
        assert {int(u) for u in last} <= set(sim.loci)
        assert sim.loci.unit_lengths.tolist() == [2, 3]
        for u in last:
            starts, num_units = sim.loci.arrays(u)
            assert sim.loci[u] == list(zip(starts.tolist(), [2, 3], num_units.tolist()))

    def test_snapshot(self):
        # sim.loci is made once until the loci change, and an earlier one doesn't change
        sim = DTWF_microsatellite_sim([(20, 2, 5), (70, 3, 4)], mutation_rate=0.2, min_chain_length=50, max_gap=20)
        sim.run(num_diploids=3, seq_lens=[100], gens=2, random_seed=1)
        before = sim.loci
        assert sim.loci is before
        num_genomes = len(before)
        sim.new_population(-1)
        assert len(before) == num_genomes
        # Only the new generation's loci are kept
        assert len(sim.loci) == 6
        assert set(sim.loci).isdisjoint(before)


class TestPieces:
    # Pieces are (left, length, offset of the leftmost position, sign)
    def test_merge(self):
        assert merge_pieces([(14, 6, 4, 1), (10, 4, 0, 1)]) == [(10, 10, 0, 1)]
        assert merge_pieces([(10, 4, 9, -1), (14, 6, 5, -1)]) == [(10, 10, 9, -1)]

    def test_merge_leaves_others_alone(self):
        assert merge_pieces([(10, 4, 0, 1), (14, 6, 5, 1)]) == [(10, 4, 0, 1), (14, 6, 5, 1)]  # offsets
        assert merge_pieces([(10, 4, 0, 1), (15, 6, 4, 1)]) == [(10, 4, 0, 1), (15, 6, 4, 1)]  # a gap
        assert merge_pieces([(10, 4, 0, 1), (14, 6, 4, -1)]) == [(10, 4, 0, 1), (14, 6, 4, -1)]  # orientations

    def test_remove_positions(self):
        assert remove_positions([(10, 10, 0, 1)], [13]) == [(10, 3, 0, 1), (14, 6, 4, 1)]
        assert remove_positions([(10, 10, 9, -1)], [13]) == [(10, 3, 9, -1), (14, 6, 5, -1)]
        assert remove_positions([(10, 10, 0, 1)], [10, 19]) == [(11, 8, 1, 1)]
        assert remove_positions([(10, 2, 0, 1)], [10, 11]) == []

    def test_remove_positions_in_several_pieces(self):
        pieces = [(10, 4, 0, 1), (20, 4, 0, 1)]
        assert remove_positions(pieces, [5, 11, 15, 22, 30]) == [
            (10, 1, 0, 1),
            (12, 2, 2, 1),
            (20, 2, 0, 1),
            (23, 1, 3, 1),
        ]


class TestWholeCopies:
    # Pieces are (left, length, offset of the leftmost position, sign)
    def test_forward_and_reversed(self):
        pieces = [(10, 4, 0, 1), (14, 6, 4, 1), (40, 10, 9, -1)]
        assert whole_copies(pieces, 10) == [(10, False, [0, 1]), (40, True, [2])]

    def test_pieces_in_any_order(self):
        assert whole_copies([(14, 6, 4, 1), (10, 4, 0, 1)], 10) == [(10, False, [1, 0])]

    def test_not_whole(self):
        assert whole_copies([(10, 9, 0, 1)], 10) == []  # too short
        assert whole_copies([(10, 4, 0, 1), (14, 6, 5, 1)], 10) == []  # offsets don't follow on
        assert whole_copies([(10, 4, 0, 1), (15, 6, 4, 1)], 10) == []  # a gap between
        assert whole_copies([(10, 4, 0, 1), (14, 6, 5, -1)], 10) == []  # orientations differ
        assert whole_copies([(10, 10, 0, -1)], 10) == []  # reversed, so must start at 9


def origin_metadata(element_length):
    """The metadata of a node of origin, recording its element, as the TE simulators do"""
    return {"transposable_elements": [{"left": 0, "right": element_length, "family": "TE"}]}


class TestRepairByRecombination:
    # Three genomes that are each a whole copy of a 10 base element: two parents, mutated
    # in different halves, and a child that takes the left half of one and the right half
    # of the other, so is unmutated throughout
    def gig(self, left_parent_mark=None):
        tables = giglib.Tables()
        origin = tables.nodes.add_row(time=np.inf, metadata=origin_metadata(10))
        left_parent = tables.nodes.add_row(time=1)
        right_parent = tables.nodes.add_row(time=1)
        child = tables.nodes.add_row(time=0, flags=tskit.NODE_IS_SAMPLE)
        for parent in (left_parent, right_parent):
            tables.iedges.add_row(parent, origin, child_left=0, child_right=10, parent_left=0, parent_right=10)
        tables.iedges.add_row(child, left_parent, child_left=0, child_right=5, parent_left=0, parent_right=5)
        tables.iedges.add_row(child, right_parent, child_left=5, child_right=10, parent_left=5, parent_right=10)
        tables.mutations.add_row(left_parent, 7, "A")  # in the half that the child doesn't take
        tables.mutations.add_row(right_parent, 2, "A")
        if left_parent_mark is not None:  # the flags of a mark at the copy's activity site
            tables.mutations.add_row(left_parent, 0, "", flags=left_parent_mark)
        tables.sort()
        return tables.graph(), origin, (left_parent, right_parent, child)

    def test_parents_are_broken(self):
        gig, origin, (left_parent, right_parent, _) = self.gig()
        pieces = element_pieces(gig)
        assert pieces[left_parent] == [(0, 7, 0, 1), (8, 2, 8, 1)]
        assert pieces[right_parent] == [(0, 2, 0, 1), (3, 7, 3, 1)]
        assert competent_copies(gig, nodes=[left_parent, right_parent]) == {
            left_parent: [],
            right_parent: [],
        }

    def test_child_is_competent(self):
        gig, origin, (_, _, child) = self.gig()
        assert element_pieces(gig)[child] == [(0, 10, 0, 1)]
        # (the node of origin's own genome is a whole copy of the element too)
        assert competent_copies(gig) == {origin: [(0, False)], child: [(0, False)]}

    def test_silenced_copy_is_not_repaired(self):
        # The child takes its activity site from the left parent, where it is silenced
        gig, origin, (_, _, child) = self.gig(left_parent_mark=giglib.MUTATION_IS_MARK | TE_MARK)
        assert element_pieces(gig)[child] == [(1, 9, 1, 1)]
        assert competent_copies(gig, nodes=[child]) == {child: []}

    def test_other_marks_are_ignored(self):
        gig, origin, (_, _, child) = self.gig(left_parent_mark=giglib.MUTATION_IS_MARK)
        assert competent_copies(gig, nodes=[child]) == {child: [(0, False)]}


class TestUnmarkedCopies:
    # A genome with a reversed copy of a 10 base element at 20 to 30 (so its activity site
    # is at 29), and a child that inherits the copy, with the given mutations on the parent
    # as (position, derived_state, flags)
    def gig(self, *mutations):
        tables = giglib.Tables()
        origin = tables.nodes.add_row(time=np.inf, metadata=origin_metadata(10))
        parent = tables.nodes.add_row(time=1)
        child = tables.nodes.add_row(time=0, flags=tskit.NODE_IS_SAMPLE)
        tables.iedges.add_row(parent, origin, child_left=20, child_right=30, parent_left=10, parent_right=0)
        tables.iedges.add_row(child, parent, child_left=20, child_right=30, parent_left=20, parent_right=30)
        for position, derived_state, flags in mutations:
            tables.mutations.add_row(parent, position, derived_state, flags=flags)
        tables.sort()
        return tables.graph(), origin, (parent, child)

    def test_unmarked(self):
        gig, origin, (parent, child) = self.gig()
        assert unmarked_copies(gig, nodes=[parent, child]) == {parent: [(20, True)], child: [(20, True)]}

    def test_marked(self):
        gig, origin, (parent, child) = self.gig((29, "", giglib.MUTATION_IS_MARK | TE_MARK))
        assert unmarked_copies(gig, nodes=[parent, child]) == {parent: [], child: []}

    def test_mutations_and_other_marks_are_ignored(self):
        gig, origin, (parent, child) = self.gig((29, "A", 0), (25, "", giglib.MUTATION_IS_MARK))
        assert unmarked_copies(gig, nodes=[child]) == {child: [(20, True)]}


class TestRebuildMutations:
    # A child that inherits the whole of a 10 base element from its node of origin, with
    # the given mutations as (node, position, derived_state, flags)
    def gig(self, *mutations):
        tables = giglib.Tables()
        origin = tables.nodes.add_row(time=np.inf, metadata=origin_metadata(10))
        child = tables.nodes.add_row(time=0, flags=tskit.NODE_IS_SAMPLE)
        tables.iedges.add_row(child, origin, child_left=0, child_right=10, parent_left=0, parent_right=10)
        nodes = {"origin": origin, "child": child}
        for node, position, derived_state, flags in mutations:
            tables.mutations.add_row(nodes[node], position, derived_state, flags=flags)
        tables.sort()
        return tables.graph(), origin, child

    def test_ancestral_states_dont_break_copies(self):
        gig, origin, child = self.gig(("origin", 3, "A", 0))
        assert competent_copies(gig, nodes=[child]) == {child: [(0, False)]}

    def test_marks_dont_break_copies(self):
        gig, origin, child = self.gig(("child", 3, "", giglib.MUTATION_IS_MARK))
        assert competent_copies(gig, nodes=[child]) == {child: [(0, False)]}

    def test_mutations_break_copies(self):
        gig, origin, child = self.gig(("origin", 3, "A", 0), ("child", 3, "C", 0))
        assert element_pieces(gig, nodes=[child]) == {child: [(0, 3, 0, 1), (4, 6, 4, 1)]}
        assert competent_copies(gig, nodes=[child]) == {child: []}


class TestTESim:
    def make_sim(self, **kwargs):
        kwargs = {"transposition_rate": 0.3, "mutation_rate": 0.01, "min_chain_length": 40, "max_gap": 5, **kwargs}
        return DTWF_TE_sim(30, [50, 150, 250], **kwargs)

    def current(self, sim):
        return [u for nodes in sim.pop.values() for u in nodes]

    def test_founders(self):
        sim = self.make_sim()
        gig = sim.run(num_diploids=3, seq_lens=[400], gens=0, random_seed=1)
        assert gig.nodes[sim.origin_node].metadata == origin_metadata(30)
        assert np.isinf(gig.nodes[sim.origin_node].time)
        # Each founder inherits its whole genome from one founder genome, which inherits
        # the copies from the node of origin, and the rest from the default homology root
        (founder_genome,) = {ie.parent for u in self.current(sim) for ie in gig.iedges_for_child(u)}
        assert [(ie.parent, ie.child_left) for ie in gig.iedges_for_child(founder_genome)] == [
            (sim.default_homology_root, 0),
            (sim.origin_node, 50),
            (sim.default_homology_root, 80),
            (sim.origin_node, 150),
            (sim.default_homology_root, 180),
            (sim.origin_node, 250),
            (sim.default_homology_root, 280),
        ]
        for u in self.current(sim):
            assert sim.copies[u] == [(50, False), (150, False), (250, False)]
            assert sim.pieces[u] == [(50, 30, 0, 1), (150, 30, 0, 1), (250, 30, 0, 1)]
            assert [(ie.child_left, ie.child_right) for ie in gig.iedges_for_child(u)] == [(0, 400)]

    def test_same_as_one_stab_at_a_time(self, monkeypatch):
        # Walking a chain of blocks skips a stretch with no homology (e.g. an insertion of the
        # element in one parent) in one stab: the simulation is identical to one that stabs
        # each position of the stretch, as before
        def run():
            return self.make_sim().run(num_diploids=5, seq_lens=[400], gens=10, random_seed=1).tables

        skipping = run()
        block_across = recombination._block_across
        skips = []

        def one_at_a_time(tables, u, v, block, direction, gap, *args, return_empty_stretch=False):
            result = block_across(tables, u, v, block, direction, gap, *args, return_empty_stretch=return_empty_stretch)
            if return_empty_stretch and result[0] is None:
                skips.append(result[1].right - result[1].left)
                x = block.u.right + gap if direction == 1 else block.u.left - 1 - gap
                return None, giglib.Segment(x, x + 1, 0)
            return result

        monkeypatch.setattr(recombination, "_block_across", one_at_a_time)
        assert run().equals(skipping, ignore_timestamps=True)
        assert max(skips) > 1  # (stretches were skipped)

    def test_bad_copies(self):
        with pytest.raises(ValueError, match="overlap"):
            DTWF_TE_sim(30, [50, 60], transposition_rate=0, mutation_rate=0, min_chain_length=40, max_gap=5)
        with pytest.raises(ValueError, match="at least one copy"):
            DTWF_TE_sim(30, [], transposition_rate=0, mutation_rate=0, min_chain_length=40, max_gap=5)
        sim = DTWF_TE_sim(30, [380], transposition_rate=0, mutation_rate=0, min_chain_length=40, max_gap=5)
        with pytest.raises(ValueError, match="within the sequence"):
            sim.run(num_diploids=3, seq_lens=[400], gens=1, random_seed=1)

    def test_no_transposition_or_mutation(self):
        sim = self.make_sim(transposition_rate=0, mutation_rate=0)
        gig = sim.run(num_diploids=5, seq_lens=[400], gens=5, random_seed=1)
        assert len(gig.mutations) == 0
        for u in self.current(sim):
            assert sim.copies[u] == [(50, False), (150, False), (250, False)]

    def test_transposition_adds_copies(self):
        sim = self.make_sim(transposition_rate=1, mutation_rate=0)
        gig = sim.run(num_diploids=5, seq_lens=[400], gens=2, random_seed=1)
        for u in self.current(sim):
            assert len(sim.copies[u]) > 3
            assert gig.sequence_length(u) > 400

    def test_mutations_break_copies(self):
        sim = self.make_sim(transposition_rate=0, mutation_rate=1)
        gig = sim.run(num_diploids=5, seq_lens=[400], gens=1, random_seed=1)
        assert len(gig.mutations) > 0
        for u in self.current(sim):
            assert sim.copies[u] == []
            # Each mutation of the child takes a position out of the pieces it inherits
            assert sum(length for _, length, _, _ in sim.pieces[u]) == 90 - len(gig.tables.mutations.ids_for_node(u))

    def test_rebuild_of_each_chromosome(self):
        # One child inherits the element onto chromosome 1 (e.g. the pool), and another onto
        # chromosome 0: each is found on its own chromosome
        tables = giglib.Tables()
        origin = tables.nodes.add_row(time=np.inf, metadata=origin_metadata(30))
        child_1 = tables.nodes.add_row(time=0, flags=tskit.NODE_IS_SAMPLE)
        child_0 = tables.nodes.add_row(time=0, flags=tskit.NODE_IS_SAMPLE)
        tables.iedges.add_row(
            child_1, origin, child_left=20, child_right=50, parent_left=0, parent_right=30, child_chromosome=1
        )
        tables.iedges.add_row(child_0, origin, child_left=0, child_right=30, parent_left=0, parent_right=30)
        tables.sort()
        gig = tables.graph()
        assert competent_copies(gig) == {origin: [(0, False)], child_0: [(0, False)]}
        assert competent_copies(gig, chromosome=1) == {child_1: [(20, False)]}
        assert element_pieces(gig, nodes=[child_0, child_1], chromosome=1) == {child_0: [], child_1: [(20, 30, 0, 1)]}
        assert unmarked_copies(gig, nodes=[child_0, child_1]) == {child_0: [(0, False)], child_1: []}
        assert unmarked_copies(gig, nodes=[child_0, child_1], chromosome=1) == {child_0: [], child_1: [(20, False)]}

    def test_rebuild_refuses_an_element_not_at_the_start(self):
        tables = giglib.Tables()
        tables.nodes.add_row(
            time=np.inf, metadata={"transposable_elements": [{"left": 5, "right": 35, "family": "TE"}]}
        )
        with pytest.raises(ValueError, match="start at position 0"):
            competent_copies(tables.graph())

    def test_silencing(self):
        sim = self.make_sim(transposition_rate=0, mutation_rate=0, silencing_rate=1)
        gig = sim.run(num_diploids=5, seq_lens=[400], gens=1, random_seed=1)
        for u in self.current(sim):
            assert sim.copies[u] == []
            # Only the activity sites are left out of the pieces, and they are marked
            assert sim.pieces[u] == [(51, 29, 1, 1), (151, 29, 1, 1), (251, 29, 1, 1)]
            marks = [(m.position, m.derived_state, m.flags) for m in gig.mutations_for_node(u)]
            assert marks == [(x, "", giglib.MUTATION_IS_MARK | TE_MARK) for x in (50, 150, 250)]

    @pytest.mark.parametrize("seed", range(5))
    @pytest.mark.parametrize("sample_crossovers", [True, False])
    @pytest.mark.parametrize("silencing_rate", [0, 0.05])
    def test_cache_matches_rebuild(self, seed, sample_crossovers, silencing_rate):
        sim = self.make_sim(sample_crossovers=sample_crossovers, silencing_rate=silencing_rate)
        gig = sim.run(num_diploids=6, seq_lens=[400], gens=12, random_seed=seed)
        current = self.current(sim)
        assert element_pieces(gig, nodes=current) == sim.pieces
        assert competent_copies(gig, nodes=current) == sim.copies

    @pytest.mark.parametrize("seed", range(5))
    def test_cache_matches_rebuild_after_simplifying(self, seed):
        sim = self.make_sim(silencing_rate=0.05)
        gig = sim.run(num_diploids=6, seq_lens=[400], gens=12, random_seed=seed)
        tables = gig.tables.copy()
        node_map = tables.simplify()
        simplified = tables.graph()
        current = self.current(sim)
        assert element_pieces(simplified, nodes=node_map[current]) == {
            node_map[u]: pieces for u, pieces in sim.pieces.items()
        }
        assert competent_copies(simplified, nodes=node_map[current]) == {
            node_map[u]: copies for u, copies in sim.copies.items()
        }

    @pytest.mark.parametrize("seed", range(3))
    def test_cache_matches_rebuild_simplifying_as_it_goes(self, seed):
        sim = self.make_sim(silencing_rate=0.05, simplify_interval=3, full_simplify_interval=6)
        gig = sim.run(num_diploids=6, seq_lens=[400], gens=12, random_seed=seed)
        gig = sim.run_more(6, 5)
        assert competent_copies(gig, nodes=self.current(sim)) == sim.copies

    def test_excision(self):
        # Every copy is excised, leaving nothing behind
        sim = self.make_sim(transposition_rate=0, mutation_rate=0, excision_rate=1)
        gig = sim.run(num_diploids=5, seq_lens=[400], gens=1, random_seed=1)
        assert len(gig.mutations) == 0
        for u in self.current(sim):
            assert sim.pieces[u] == []
            assert gig.sequence_length(u) == 400 - 3 * 30

    @pytest.mark.parametrize("seed", range(3))
    def test_cache_matches_rebuild_with_excision(self, seed):
        sim = self.make_sim(silencing_rate=0.05, excision_rate=0.1)
        gig = sim.run(num_diploids=6, seq_lens=[400], gens=12, random_seed=seed)
        current = self.current(sim)
        assert element_pieces(gig, nodes=current) == sim.pieces
        tables = gig.tables.copy()
        node_map = tables.simplify()
        assert element_pieces(tables.graph(), nodes=node_map[current]) == {
            node_map[u]: pieces for u, pieces in sim.pieces.items()
        }

    def test_selection(self):
        # Individuals with more than 7 competent copies (in both genomes) have fitness 0,
        # so are never parents
        sim = self.make_sim(transposition_rate=0.1, mutation_rate=0, fitness=lambda n, length: float(n <= 7))
        gig = sim.run(num_diploids=10, seq_lens=[400], gens=5, random_seed=1)
        copies = competent_copies(gig)
        nodes = collections.defaultdict(list)  # the genomes of each individual
        for u, individual in enumerate(gig.tables.nodes.individual):
            nodes[int(individual)].append(u)
        num_copies = {i: sum(len(copies.get(u, [])) for u in genomes) for i, genomes in nodes.items() if i >= 0}
        parents = {p for i in num_copies for p in gig.tables.individuals[i].parents}
        assert max(num_copies.values()) > 7  # (so some individuals couldn't be parents)
        assert all(num_copies[p] <= 7 for p in parents)

    def test_selection_with_no_fit_parents(self):
        sim = self.make_sim(fitness=lambda n, length: 0)
        with pytest.raises(ValueError, match="must not all be zero"):
            sim.run(num_diploids=5, seq_lens=[400], gens=1, random_seed=1)


@pytest.mark.parametrize("cls", [DTWF_TE_sim, DTWF_TE_mark_sim])
class TestTEEdgeCases:
    def make_sim(self, cls, **kwargs):
        kwargs = {"transposition_rate": 0, "mutation_rate": 0, "min_chain_length": 20, "max_gap": 0, **kwargs}
        return cls(30, [50], **kwargs)

    @pytest.mark.parametrize("name", ["transposition_rate", "silencing_rate", "excision_rate", "focal_share"])
    @pytest.mark.parametrize("rate", [-0.1, 1.1, float("nan")])
    def test_rates_are_probabilities(self, cls, name, rate):
        with pytest.raises(ValueError, match=f"{name} must be a probability"):
            self.make_sim(cls, **{name: rate})

    def test_element_length(self, cls):
        with pytest.raises(ValueError, match="element_length must be at least 1"):
            cls(0, [50], transposition_rate=0, mutation_rate=0, min_chain_length=20, max_gap=0)

    def test_copies_within_the_sequence(self, cls):
        with pytest.raises(ValueError, match="within the sequence"):
            cls(30, [-1], transposition_rate=0, mutation_rate=0, min_chain_length=20, max_gap=0)
        sim = cls(30, [180], transposition_rate=0, mutation_rate=0, min_chain_length=20, max_gap=0)
        with pytest.raises(ValueError, match="within the sequence"):
            sim.run(num_diploids=2, seq_lens=[200], gens=0, random_seed=1)

    @pytest.mark.parametrize("rate", [-0.1, float("inf"), float("nan")])
    def test_mutation_rate(self, cls, rate):
        with pytest.raises(ValueError, match="mutation_rate must be finite and not negative"):
            self.make_sim(cls, mutation_rate=rate)
        self.make_sim(cls, mutation_rate=2)  # (a rate, not a probability)

    def test_lengths_after_no_generations(self, cls):
        sim = self.make_sim(cls)
        sim.run(num_diploids=2, seq_lens=[200], gens=0, random_seed=1)
        assert set(sim.genome_lengths.values()) == {200}

    def test_negative_fitness(self, cls):
        sim = self.make_sim(cls, fitness=lambda n, length: -1)
        with pytest.raises(ValueError, match="finite and none negative"):
            sim.run(num_diploids=2, seq_lens=[200], gens=2, random_seed=1)

    def test_empty_genome(self, cls):
        # With min_chain_length shorter than the element, a crossover can join two different
        # copies (one made by transposition from the other), losing what is between them, so
        # a genome can be left with a single copy, which excision then removes. (Seeds found
        # by trying)
        seed, gens = {DTWF_TE_sim: (26, 3), DTWF_TE_mark_sim: (9, 3)}[cls]
        sim = cls(
            30, [0, 31], transposition_rate=0.3, excision_rate=0.3, mutation_rate=0, min_chain_length=1, max_gap=0
        )
        sim.run(num_diploids=4, seq_lens=[61], gens=gens, random_seed=seed)
        empty = [u for u, length in sim.genome_lengths.items() if length == 0]
        assert len(empty) > 0
        assert all(sim.copies[u] == [] for u in empty)
        # An empty genome has no place for a crossover with the other genome of its individual
        u = empty[0]
        (other,) = (v for genomes in sim.pop.values() if u in genomes for v in genomes if v != u)
        assert sim.find_crossover(u, other, sim.rng) is None
        # So a meiosis of that individual passes on one of its genomes whole, and the
        # simulation goes on
        child_lengths = set()
        for _ in range(20):
            *_, segments = sim.crossover_segments((u, other), sim.rng)
            child_lengths.add(sum(segment[2] for segment in segments))
        assert child_lengths == {0, sim.genome_lengths[other]}
        sim.run_more(4, 5)

    def test_very_large_fitness(self, cls):
        sim = self.make_sim(cls, fitness=lambda n, length: 1e308)
        sim.run(num_diploids=2, seq_lens=[200], gens=2, random_seed=1)

    def test_every_copy_lost(self, cls):
        # Simplifying fully once every copy is excised removes the node of origin
        sim = self.make_sim(cls, excision_rate=1, full_simplify_interval=1)
        gig = sim.run(num_diploids=3, seq_lens=[200], gens=3, random_seed=1)
        assert sim.origin_node is None
        assert all(length == 170 for length in sim.genome_lengths.values())
        samples = [int(u) for u in gig.sample_nodes().ids]
        for rebuild in (element_pieces, competent_copies, unmarked_copies):
            assert rebuild(gig) == {}
            assert rebuild(gig, samples) == {u: [] for u in samples}

    def test_wrong_family(self, cls):
        # A family the GIG doesn't record is an error, even with no copies left in a genome
        sim = self.make_sim(cls, excision_rate=1)
        gig = sim.run(num_diploids=3, seq_lens=[200], gens=1, random_seed=1)
        samples = [int(u) for u in gig.sample_nodes().ids]
        for rebuild in (element_pieces, competent_copies, unmarked_copies):
            assert rebuild(gig, samples, family="TE") == {u: [] for u in samples}  # (all excised)
            with pytest.raises(ValueError, match="0 elements of family 'LINE'"):
                rebuild(gig, samples, family="LINE")


@pytest.mark.parametrize("cls", [DTWF_TE_sim, DTWF_TE_mark_sim])
class TestTEPool:
    # The pool of unlinked copies (chromosome POOL), with an element of length 30
    def make_sim(self, cls, copies=(), **kwargs):
        kwargs = {"transposition_rate": 0, "mutation_rate": 0, "min_chain_length": 40, "max_gap": 0, **kwargs}
        return cls(30, list(copies), **kwargs)

    def current(self, sim):
        return [u for nodes in sim.pop.values() for u in nodes]

    def rebuild(self, cls):
        return competent_copies if cls is DTWF_TE_sim else unmarked_copies

    def test_founders(self, cls):
        sim = self.make_sim(cls, copies=[50], pool_copies=3)
        gig = sim.run(num_diploids=3, seq_lens=[400], gens=0, random_seed=1)
        (founder_genome,) = {ie.parent for u in self.current(sim) for ie in gig.iedges_for_child(u)}
        pool = [
            (ie.parent, ie.child_left, ie.parent_left) for ie in gig.iedges_for_child(founder_genome, chromosome=POOL)
        ]
        assert pool == [(sim.origin_node, 0, 0), (sim.origin_node, 30, 0), (sim.origin_node, 60, 0)]
        for u in self.current(sim):
            assert sim.pool[u] == 3
            assert sim.copies[u] == [(50, False)]
            assert [(ie.child_left, ie.child_right) for ie in gig.iedges_for_child(u, chromosome=POOL)] == [(0, 90)]
            assert sim.genome_lengths[u] == 400 + 90

    def test_only_in_the_pool(self, cls):
        sim = self.make_sim(cls, pool_copies=1)
        sim.run(num_diploids=2, seq_lens=[400], gens=0, random_seed=1)
        assert all(sim.copies[u] == [] and sim.pool[u] == 1 for u in self.current(sim))

    @pytest.mark.parametrize("pool_copies", [-1, 1.5])
    def test_bad_pool_copies(self, cls, pool_copies):
        with pytest.raises(ValueError, match="pool_copies must be a whole number"):
            self.make_sim(cls, pool_copies=pool_copies)

    def test_needs_a_copy(self, cls):
        with pytest.raises(ValueError, match="at least one copy"):
            self.make_sim(cls)

    def test_each_copy_passed_on_with_probability_half(self, cls):
        # With no transposition, a child's pool has each copy of its parent's two pools (of
        # 20 each) independently with probability 1/2: Binomial(40, 1/2), with a mean of 20
        # (a standard error of about 0.2 here) and a variance of 10 (about 0.6). Copies passed
        # on together (e.g. a whole pool) would give the same mean, but a larger variance
        sim = self.make_sim(cls, pool_copies=20)
        gig = sim.run(num_diploids=250, seq_lens=[400], gens=1, random_seed=1)
        sizes = [sim.pool[u] for u in self.current(sim)]
        assert abs(np.mean(sizes) - 20) < 1
        assert abs(np.var(sizes) - 10) < 3
        for u in self.current(sim):
            # The pool inherits whole copies from the two genomes of one parent, on their pools
            iedges = list(gig.iedges_for_child(u, chromosome=POOL))
            assert sum(ie.child_right - ie.child_left for ie in iedges) == 30 * sim.pool[u]
            assert all(ie.parent_chromosome == POOL and ie.parent_left % 30 == 0 for ie in iedges)
            assert len({gig.nodes[ie.parent].individual for ie in iedges}) <= 1

    def test_deaths_are_dropped(self, cls):
        for kwargs in ({"mutation_rate": 1}, {"silencing_rate": 1}):
            sim = self.make_sim(cls, copies=[50], pool_copies=5, **kwargs)
            sim.run(num_diploids=5, seq_lens=[400], gens=1, random_seed=1)
            assert set(sim.pool.values()) == {0}

    def test_pool_only(self, cls):
        # With focal_share 0, every new copy goes into the pool, so the focal chromosome
        # stays as the founders' (with no copies)
        sim = self.make_sim(cls, pool_copies=2, transposition_rate=0.3, focal_share=0)
        sim.run(num_diploids=10, seq_lens=[400], gens=10, random_seed=1)
        assert sum(sim.pool.values()) > 4 * 10  # (the founders' total)
        for u in self.current(sim):
            assert sim.copies[u] == []
            assert sim.genome_lengths[u] == 400 + 30 * sim.pool[u]

    @pytest.mark.parametrize("seed", range(3))
    def test_cache_same_as_the_gig(self, cls, seed):
        # Copies move both ways between the focal chromosome and the pool, and the cache of
        # each is what the GIG gives, before and after simplifying
        sim = self.make_sim(
            cls,
            copies=[50, 150],
            pool_copies=2,
            transposition_rate=0.3,
            focal_share=0.5,
            mutation_rate=0.005,
            silencing_rate=0.02,
            excision_rate=0.05,
        )
        gig = sim.run(num_diploids=6, seq_lens=[400], gens=10, random_seed=seed)
        current = self.current(sim)
        rebuild = self.rebuild(cls)
        assert rebuild(gig, nodes=current) == sim.copies
        assert rebuild(gig, nodes=current, chromosome=POOL) == {
            u: [(30 * k, False) for k in range(n)] for u, n in sim.pool.items()
        }
        if cls is DTWF_TE_sim:
            assert element_pieces(gig, nodes=current) == sim.pieces
        tables = gig.tables.copy()
        node_map = tables.simplify(current)
        assert rebuild(tables.graph(), nodes=node_map[current], chromosome=POOL) == {
            int(node_map[u]): [(30 * k, False) for k in range(n)] for u, n in sim.pool.items()
        }
        # Some copies on the focal chromosome came from the pool, and some in the pool from it
        iedges = gig.tables.iedges
        assert np.any((iedges.child_chromosome == 0) & (iedges.parent_chromosome == POOL))
        assert np.any(
            (iedges.child_chromosome == POOL) & (iedges.parent_chromosome == 0) & (iedges.parent != sim.origin_node)
        )

    def test_fitness_counts_the_pool(self, cls):
        sim = self.make_sim(cls, copies=[50], pool_copies=3, fitness=lambda n, length: n + length / 1000)
        sim.run(num_diploids=2, seq_lens=[400], gens=0, random_seed=1)
        assert sim.parent_weights(list(sim.pop)) == [2 * 4 + 2 * 490 / 1000] * 2

    def test_tree_below_reaches_the_pool(self, cls):
        sim = self.make_sim(cls, copies=[50], pool_copies=2, transposition_rate=0.3, focal_share=0.5)
        gig = sim.run(num_diploids=4, seq_lens=[400], gens=4, random_seed=1)
        tree = gig.tree_below(sim.origin_node, 0)
        chromosomes = {tip.locus.chromosome for tip in tree.samples()}
        assert chromosomes == {0, POOL}


@pytest.mark.parametrize("cls", [DTWF_TE_sim, DTWF_TE_mark_sim])
class TestTEGenomeLengths:
    # Founders of length 400, with 3 copies of an element of length 30
    def make_sim(self, cls, **kwargs):
        kwargs = {"transposition_rate": 0.3, "mutation_rate": 0.01, "min_chain_length": 40, "max_gap": 5, **kwargs}
        return cls(30, [50, 150, 250], **kwargs)

    @pytest.mark.parametrize("seed", range(3))
    def test_lengths(self, cls, seed):
        sim = self.make_sim(cls, silencing_rate=0.05, excision_rate=0.1)
        gig = sim.run(num_diploids=6, seq_lens=[400], gens=12, random_seed=seed)
        assert sim.genome_lengths == {u: gig.sequence_length(u) for u in sim.genome_lengths}

    @pytest.mark.parametrize("seed", range(3))
    def test_length_counts_all_the_element(self, cls, seed):
        # With one family and no other changes in length, a genome is the founders' 310
        # positions outside the element, plus all its material of the element, dead or alive.
        # (With max_gap above 0, a crossover can bridge a small gap, duplicating or deleting
        # a few positions, which is another change in length)
        sim = self.make_sim(cls, max_gap=0, silencing_rate=0.05, excision_rate=0.1)
        gig = sim.run(num_diploids=6, seq_lens=[400], gens=12, random_seed=seed)
        (element,) = annotations.anchored(gig, "transposable_elements")
        found = annotations.descent(gig, [element], nodes=list(sim.genome_lengths))
        for u, length in sim.genome_lengths.items():
            (pieces,) = found[u]
            assert length == 310 + sum(piece.segment.right - piece.segment.left for piece in pieces)

    def test_selection_on_length(self, cls):
        # Individuals longer than 900 in all (both genomes) have fitness 0, so are never parents
        sim = self.make_sim(
            cls, transposition_rate=0.1, mutation_rate=0, fitness=lambda n, length: float(length <= 900)
        )
        gig = sim.run(num_diploids=10, seq_lens=[400], gens=5, random_seed=1)
        nodes = collections.defaultdict(list)  # the genomes of each individual
        for u, individual in enumerate(gig.tables.nodes.individual):
            nodes[int(individual)].append(u)
        lengths = {i: sum(gig.sequence_length(u) for u in genomes) for i, genomes in nodes.items() if i >= 0}
        parents = {p for i in lengths for p in gig.tables.individuals[i].parents}
        assert max(lengths.values()) > 900  # (so some individuals couldn't be parents)
        assert all(lengths[p] <= 900 for p in parents)


@pytest.mark.parametrize("cls", [DTWF_TE_sim, DTWF_TE_mark_sim])
class TestTENoPlaceForACrossover:
    # In a short genome, insertions soon leave no chain of homology as long as
    # min_chain_length between a parent's two genomes

    def simulate(self, cls, require_crossover):
        sim = cls(
            20,
            [50, 150, 250],
            transposition_rate=0.5,
            mutation_rate=0,
            min_chain_length=40,
            max_gap=0,
            require_crossover=require_crossover,
        )
        sim.run(num_diploids=5, seq_lens=[300], gens=10, random_seed=1)
        return sim

    def test_error_if_required(self, cls):
        with pytest.raises(ValueError, match="No place for a crossover"):
            self.simulate(cls, require_crossover=True)

    def test_genome_passed_on_whole(self, cls):
        # Some children then inherit from only one of their parent's genomes
        sim = self.simulate(cls, require_crossover=False)
        parents = {}
        for ie in sim.tables.iedges:
            parents.setdefault(ie.child, set()).add(ie.parent)
        assert any(len(ps) == 1 and sim.origin_node not in ps for ps in parents.values())


class TestTEMarkSim:
    def make_sim(self, **kwargs):
        kwargs = {"transposition_rate": 0.3, "mutation_rate": 0.01, "min_chain_length": 40, "max_gap": 5, **kwargs}
        return DTWF_TE_mark_sim(30, [50, 150, 250], **kwargs)

    def current(self, sim):
        return [u for nodes in sim.pop.values() for u in nodes]

    def marks(self, gig, u):
        return [m.position for m in gig.mutations_for_node(u) if m.is_mark()]

    def test_founders(self):
        sim = self.make_sim()
        gig = sim.run(num_diploids=3, seq_lens=[400], gens=0, random_seed=1)
        assert gig.nodes[sim.origin_node].metadata == origin_metadata(30)
        for u in self.current(sim):
            assert sim.copies[u] == [(50, False), (150, False), (250, False)]

    def test_no_transposition_or_mutation(self):
        sim = self.make_sim(transposition_rate=0, mutation_rate=0)
        gig = sim.run(num_diploids=5, seq_lens=[400], gens=5, random_seed=1)
        assert len(gig.mutations) == 0
        for u in self.current(sim):
            assert sim.copies[u] == [(50, False), (150, False), (250, False)]

    def test_transposition_adds_copies(self):
        sim = self.make_sim(transposition_rate=1, mutation_rate=0)
        gig = sim.run(num_diploids=5, seq_lens=[400], gens=2, random_seed=1)
        for u in self.current(sim):
            assert len(sim.copies[u]) > 3
            assert gig.sequence_length(u) > 400

    def test_mutation_marks_the_activity_site(self):
        sim = self.make_sim(transposition_rate=0, mutation_rate=1)
        gig = sim.run(num_diploids=5, seq_lens=[400], gens=1, random_seed=1)
        for u in self.current(sim):
            assert sim.copies[u] == []
            assert self.marks(gig, u) == [50, 150, 250]
            assert sum(not m.is_mark() for m in gig.mutations_for_node(u)) == 3
            for m in gig.mutations_for_node(u):
                assert m.is_mark() == bool(m.flags & TE_MARK)

    def test_silencing_marks_the_activity_site(self):
        sim = self.make_sim(transposition_rate=0, mutation_rate=0, silencing_rate=1)
        gig = sim.run(num_diploids=5, seq_lens=[400], gens=1, random_seed=1)
        for u in self.current(sim):
            assert sim.copies[u] == []
            assert self.marks(gig, u) == [50, 150, 250]
            assert len(gig.mutations_for_node(u)) == 3

    def test_tree_below_origin(self):
        # Every copy of the activity site in the samples is a sample of the genealogy from the
        # node of origin, and the lineages of the two founder copies only merge there
        sim = DTWF_TE_mark_sim(30, [100, 500], transposition_rate=0.1, mutation_rate=0, min_chain_length=60, max_gap=5)
        gig = sim.run(num_diploids=5, seq_lens=[1000], gens=20, random_seed=1)
        samples = gig.sample_nodes().ids
        num_copies = sum(len(gig.trace_down(sim.origin_node, left=0, right=1).get(u, [])) for u in samples)
        tree = gig.tree_below(sim.origin_node, 0)
        assert len(tree.samples()) == num_copies > 2
        assert tree.root.node == sim.origin_node
        assert tree.time(tree.root) == np.inf
        ts = tree.to_tree_sequence(infinite_time=100).simplify()
        assert ts.num_samples == num_copies
        root = ts.first().root
        assert ts.node(root).metadata["node"] == sim.origin_node
        assert ts.first().num_children(root) == 2

    @pytest.mark.parametrize("simplify", [False, True])
    def test_host_genealogy(self, simplify):
        # Keeping the whole genome of the default homology root, with aligned coordinates,
        # closes the gaps left by the copies, giving the host genomes without them: colinear,
        # so a tree sequence (with no gaps between crossovers, which would leave small indels)
        sim = self.make_sim(transposition_rate=0.1, mutation_rate=0, min_chain_length=60, max_gap=0)
        gig = sim.run(num_diploids=5, seq_lens=[1000], gens=20, random_seed=1)
        samples = self.current(sim)
        root = sim.default_homology_root
        if simplify:
            tables = gig.tables.copy()
            node_map = tables.simplify(samples)  # (keeps the root)
            gig, samples, root = tables.graph(), node_map[samples], node_map[root]
        host = gig.keep_intervals(root, [(0, 1000)], align_coordinates=True)
        assert {host.sequence_length(u) for u in samples} == {1000 - 3 * 30}
        ts = host.to_tree_sequence(infinite_time=100)
        assert ts.sequence_length == 1000 - 3 * 30

    @pytest.mark.parametrize("seed", range(5))
    @pytest.mark.parametrize("sample_crossovers", [True, False])
    @pytest.mark.parametrize("silencing_rate", [0, 0.05])
    def test_cache_matches_rebuild(self, seed, sample_crossovers, silencing_rate):
        sim = self.make_sim(sample_crossovers=sample_crossovers, silencing_rate=silencing_rate)
        gig = sim.run(num_diploids=6, seq_lens=[400], gens=12, random_seed=seed)
        assert unmarked_copies(gig, nodes=self.current(sim)) == sim.copies

    @pytest.mark.parametrize("seed", range(5))
    def test_cache_matches_rebuild_after_simplifying(self, seed):
        sim = self.make_sim(silencing_rate=0.05)
        gig = sim.run(num_diploids=6, seq_lens=[400], gens=12, random_seed=seed)
        tables = gig.tables.copy()
        node_map = tables.simplify()
        current = node_map[self.current(sim)]
        assert unmarked_copies(tables.graph(), nodes=current) == {
            node_map[u]: copies for u, copies in sim.copies.items()
        }

    @pytest.mark.parametrize("seed", range(3))
    def test_cache_matches_rebuild_simplifying_as_it_goes(self, seed):
        sim = self.make_sim(silencing_rate=0.05, simplify_interval=3, full_simplify_interval=6)
        gig = sim.run(num_diploids=6, seq_lens=[400], gens=12, random_seed=seed)
        gig = sim.run_more(6, 5)
        assert unmarked_copies(gig, nodes=self.current(sim)) == sim.copies

    def test_excision_leaves_no_marks(self):
        sim = self.make_sim(transposition_rate=0, mutation_rate=0, excision_rate=1)
        gig = sim.run(num_diploids=5, seq_lens=[400], gens=1, random_seed=1)
        assert len(gig.mutations) == 0
        for u in self.current(sim):
            assert sim.copies[u] == []
            assert gig.sequence_length(u) == 400 - 3 * 30

    @pytest.mark.parametrize("seed", range(3))
    def test_cache_matches_rebuild_with_excision(self, seed):
        sim = self.make_sim(silencing_rate=0.05, excision_rate=0.1)
        gig = sim.run(num_diploids=6, seq_lens=[400], gens=12, random_seed=seed)
        current = self.current(sim)
        assert unmarked_copies(gig, nodes=current) == sim.copies
        tables = gig.tables.copy()
        node_map = tables.simplify()
        assert unmarked_copies(tables.graph(), nodes=node_map[current]) == {
            node_map[u]: copies for u, copies in sim.copies.items()
        }


def provenance_parameters(gig):
    return [json.loads(row.record)["parameters"] for row in gig.provenances]


class TestProvenance:
    """
    Each run of a simulator adds one provenance record, with the simulator's parameters
    and the run's arguments, including its random seed
    """

    def microsatellite_sim(self, **kwargs):
        return DTWF_microsatellite_sim([(20, 2, 5)], mutation_rate=0.2, min_chain_length=100, max_gap=20, **kwargs)

    def test_run(self):
        gig = DTWF_no_recombination_sim().run(num_diploids=3, seq_lens=[100], gens=2, random_seed=1)
        (parameters,) = provenance_parameters(gig)
        assert parameters["command"] == "run"
        assert parameters["simulator"] == {
            "class": "giglib.tools.simulation.no_recombination.DTWF_no_recombination_sim",
            "record_version": 1,
            "not_restorable": [],
            "parameters": {
                "skip_validate": False,
                "initial_sizes": None,
                "simplify_interval": None,
                "full_simplify_interval": None,
            },
        }
        assert parameters["random_seed"] == 1
        assert parameters["gens"] == 2

    def test_constructor_arguments_copied(self):
        # Changing a list given to the constructor afterwards doesn't change the record
        loci = [(20, 2, 5)]
        sim = DTWF_microsatellite_sim(loci, mutation_rate=0.2, min_chain_length=100, max_gap=20)
        loci.clear()
        (parameters,) = provenance_parameters(sim.run(num_diploids=3, seq_lens=[100], gens=1, random_seed=1))
        assert parameters["simulator"]["parameters"]["loci"] == [[20, 2, 5]]

    def test_constructor_argument_that_cant_be_recorded(self):
        # (loci as a generator, which the constructor sorts, is recorded by its repr)
        with pytest.warns(UserWarning, match="recorded by its repr"):
            DTWF_microsatellite_sim(iter([(20, 2, 5)]), mutation_rate=0.2, min_chain_length=100, max_gap=20)

    def test_constructor_arguments(self):
        sim = self.microsatellite_sim(simplify_interval=2)
        gig = sim.run(num_diploids=3, seq_lens=[100], gens=4, random_seed=1)
        (parameters,) = provenance_parameters(gig)  # (simplifying as it goes adds no records)
        recorded = parameters["simulator"]["parameters"]
        assert recorded["loci"] == [[20, 2, 5]]
        assert recorded["mutation_rate"] == 0.2
        assert recorded["simplify_interval"] == 2
        assert recorded["centromere"] is None  # (defaults are recorded too)

    def test_seed_drawn_and_recorded(self):
        gig = self.microsatellite_sim().run(num_diploids=3, seq_lens=[100], gens=3)
        (parameters,) = provenance_parameters(gig)
        again = self.microsatellite_sim().run(
            num_diploids=3, seq_lens=[100], gens=3, random_seed=parameters["random_seed"]
        )
        assert again.tables.equals(gig.tables, ignore_timestamps=True)

    @pytest.mark.parametrize("cls", [DTWF_no_recombination_sim, DTWF_one_break_no_rec_inversions_slow_sim])
    def test_run_more(self, cls):
        sim = cls()
        sim.run(num_diploids=3, seq_lens=[100], gens=2, random_seed=1)
        state = sim.rng.bit_generator.state
        gig = sim.run_more(num_diploids=3, gens=2)
        assert [p["command"] for p in provenance_parameters(gig)] == ["run", "run_more"]
        assert provenance_parameters(gig)[1]["rng_state"] == state
        gig = sim.run_more(num_diploids=3, gens=2, random_seed=5)
        assert provenance_parameters(gig)[2]["random_seed"] == 5
        assert provenance_parameters(gig)[2]["rng_state"] is None

    def test_run_from_graph(self):
        sim = self.microsatellite_sim()
        gig = sim.run(num_diploids=3, seq_lens=[100], gens=2, random_seed=1)
        founders = [u for nodes in sim.pop.values() for u in nodes]
        gig = self.microsatellite_sim().run_from_graph(gig, 2, random_seed=2)
        first, second = provenance_parameters(gig)  # (the GIG's own record is kept)
        assert first["command"] == "run"
        assert second["command"] == "run_from_graph"
        assert second["founders"] == sorted(founders)
        assert second["random_seed"] == 2

    def test_run_from_tree_sequence(self):
        ts = microsatellites_tree_sequence(
            4,
            100,
            [(20, "AT")],
            max_units=5,
            population_size=100,
            recombination_rate=0,
            mutation_rate=0.01,
            random_seed=1,
        )
        gig = self.microsatellite_sim().run_from_tree_sequence(ts, {20: "AT"}, 2, random_seed=3)
        commands = [p["command"] for p in provenance_parameters(gig)]
        assert commands == [json.loads(row.record)["parameters"]["command"] for row in ts.provenances()] + [
            "indels.from_tree_sequence",
            "run_from_tree_sequence",
        ]
        assert provenance_parameters(gig)[-1]["microsatellites"] == {"20": "AT"}

    def test_single_origin(self):
        gig = sim_single_origin(5, 10, duplication_rate=0.2, deletion_rate=0.1, simplify_interval=3)
        (parameters,) = provenance_parameters(gig)
        assert parameters["command"] == "sim_single_origin"
        assert parameters["simplify_interval"] == 3
        again = sim_single_origin(
            5, 10, duplication_rate=0.2, deletion_rate=0.1, simplify_interval=3, random_seed=parameters["random_seed"]
        )
        assert again.tables.equals(gig.tables, ignore_timestamps=True)


@pytest.mark.parametrize("cls", [DTWF_TE_sim, DTWF_TE_mark_sim])
class TestTEResuming:
    """
    A TE simulation saved to a file can be continued from the file alone: the simulator is
    made from its provenance record (from_graph), and its cache from the GIG (run_from_graph)
    """

    def make_sim(self, cls, **kwargs):
        kwargs = {"transposition_rate": 0.3, "mutation_rate": 0.01, "min_chain_length": 40, "max_gap": 5, **kwargs}
        return cls(30, [50, 150, 250], **kwargs)

    @pytest.mark.parametrize("simplify_interval", [None, 3])
    def test_cache_rebuilt(self, cls, tmp_path, simplify_interval):
        sim = self.make_sim(cls, silencing_rate=0.05, simplify_interval=simplify_interval)
        sim.run(num_diploids=4, seq_lens=[400], gens=8, random_seed=1).dump(tmp_path / "sim.gig")
        gig = giglib.load(tmp_path / "sim.gig")
        resumed = cls.from_graph(gig)
        assert resumed.mutation_rate == 0.01
        assert resumed.silencing_rate == 0.05
        resumed.run_from_graph(gig, 0, random_seed=2)
        assert resumed.copies == sim.copies
        assert resumed.origin_node == sim.origin_node

    def test_pool_rebuilt(self, cls, tmp_path):
        sim = self.make_sim(cls, pool_copies=2, focal_share=0.5, simplify_interval=3)
        gig = sim.run(num_diploids=4, seq_lens=[400], gens=8, random_seed=1)
        resumed = cls.from_graph(gig)
        resumed.run_from_graph(gig, 0, random_seed=2)
        assert resumed.pool == sim.pool
        assert resumed.copies == sim.copies
        more = resumed.run_from_graph(gig, 5, random_seed=2)  # (the pool is continued too)
        current = [u for nodes in resumed.pop.values() for u in nodes]
        assert {u: len(c) for u, c in competent_copies(more, current, chromosome=POOL).items()} == resumed.pool

    def test_continued(self, cls):
        gig = self.make_sim(cls).run(num_diploids=4, seq_lens=[400], gens=5, random_seed=1)
        resumed = cls.from_graph(gig)
        more = resumed.run_from_graph(gig, 5, random_seed=2)
        assert [p["command"] for p in provenance_parameters(more)] == ["run", "run_from_graph"]
        current = [u for nodes in resumed.pop.values() for u in nodes]
        assert resumed.copies == {u: copies for u, copies in unmarked_or_competent(cls, more, current).items()}

    def test_no_other_chromosomes(self, cls):
        gig = self.make_sim(cls).run(num_diploids=2, seq_lens=[400], gens=1, random_seed=1)
        tables = gig.dump_tables()
        founder = int(gig.sample_nodes(time=0).ids[0])
        root = tables.nodes.add_row(1e6)
        tables.iedges.add_row(founder, root, child_right=10, child_chromosome=2, parent_chromosome=2)
        tables.sort()
        with pytest.raises(ValueError, match=r"no chromosomes other than \[0, 1\]"):
            cls.from_graph(gig).run_from_graph(tables.graph(), 1)

    def test_element_length_must_match(self, cls):
        gig = self.make_sim(cls).run(num_diploids=2, seq_lens=[400], gens=1, random_seed=1)
        with pytest.raises(ValueError, match="not element_length"):
            cls(20, [50], transposition_rate=0, mutation_rate=0, min_chain_length=20, max_gap=0).run_from_graph(gig, 1)

    def test_fitness_must_be_given(self, cls):
        def fitness(num_copies, genome_length):
            return 1.0

        gig = self.make_sim(cls, fitness=fitness).run(num_diploids=2, seq_lens=[400], gens=1, random_seed=1)
        with pytest.raises(ValueError, match=r"must be given: \['fitness'\]"):
            cls.from_graph(gig)
        assert cls.from_graph(gig, fitness=fitness).fitness is fitness


def unmarked_or_competent(cls, gig, nodes):
    if cls is DTWF_TE_mark_sim:
        return unmarked_copies(gig, nodes)
    return competent_copies(gig, nodes)


class TestFromGraph:
    def test_parameters_replaced(self):
        gig = DTWF_no_recombination_sim(simplify_interval=2).run(num_diploids=2, seq_lens=[100], gens=2)
        assert DTWF_no_recombination_sim.from_graph(gig).simplify_interval == 2
        assert DTWF_no_recombination_sim.from_graph(gig, simplify_interval=3).simplify_interval == 3

    def test_latest_record_of_the_class(self):
        gig = DTWF_no_recombination_sim(simplify_interval=2).run(num_diploids=2, seq_lens=[100], gens=2)
        tables = gig.dump_tables()
        tables.provenances.add_row(giglib.provenance.make_record({"command": "other"}))
        tables.provenances.add_row("[]")  # (records of other programs, or not JSON)
        tables.provenances.add_row("not JSON")
        assert DTWF_no_recombination_sim.from_graph(tables.graph()).simplify_interval == 2

    def test_no_record(self):
        gig = DTWF_no_recombination_sim().run(num_diploids=2, seq_lens=[100], gens=2)
        with pytest.raises(ValueError, match="no provenance record of a run of"):
            DTWF_one_break_no_rec_inversions_slow_sim.from_graph(gig)

    def test_other_version(self):
        gig = DTWF_no_recombination_sim().run(num_diploids=2, seq_lens=[100], gens=2)
        tables = gig.dump_tables()
        record = json.loads(tables.provenances[0].record)
        record["parameters"]["simulator"]["record_version"] = 2
        tables.provenances.clear()
        tables.provenances.add_row(json.dumps(record))
        with pytest.raises(ValueError, match="of version 2, not 1"):
            DTWF_no_recombination_sim.from_graph(tables.graph())

    def test_microsatellites(self):
        sim = DTWF_microsatellite_sim([(20, 2, 5)], mutation_rate=0.2, min_chain_length=100, max_gap=20)
        gig = sim.run(num_diploids=3, seq_lens=[100], gens=3, random_seed=1)
        resumed = DTWF_microsatellite_sim.from_graph(gig)
        resumed.run_from_graph(gig, 0, random_seed=2)
        assert resumed.loci == sim.loci

    def test_microsatellites_with_a_centromere(self):
        # The loci are recorded as lists, and sorted with the centromere when restored: the
        # restored simulator runs as the original did
        sim = DTWF_microsatellite_sim(
            [(20, 2, 5)], centromere=(70, 2, 5), mutation_rate=0.2, min_chain_length=100, max_gap=20
        )
        gig = sim.run(num_diploids=3, seq_lens=[100], gens=3, random_seed=1)
        again = DTWF_microsatellite_sim.from_graph(gig).run(num_diploids=3, seq_lens=[100], gens=3, random_seed=1)
        assert again.tables.equals(gig.tables, ignore_provenance=True)

    def test_microsatellites_on_several_chromosomes(self):
        # The loci are a dict with integer keys (chromosomes), recorded as strings
        sim = DTWF_microsatellite_sim(
            {0: [(20, 2, 5)], 2: [(30, 2, 6)]}, mutation_rate=0.2, min_chain_length=30, max_gap=20
        )
        gig = sim.run(num_diploids=3, seq_lens=[100, 50, 60], gens=3, random_seed=1)
        again = DTWF_microsatellite_sim.from_graph(gig).run(
            num_diploids=3, seq_lens=[100, 50, 60], gens=3, random_seed=1
        )
        assert again.tables.equals(gig.tables, ignore_provenance=True)

    def test_longdouble_must_be_given(self):
        # A longdouble is recorded by its repr() (with a warning), so can't be restored
        with pytest.warns(UserWarning, match="longdouble"):
            gig = DTWF_no_recombination_sim(simplify_interval=np.longdouble(2)).run(
                num_diploids=2, seq_lens=[100], gens=2
            )
        with pytest.raises(ValueError, match="simplify_interval"):
            DTWF_no_recombination_sim.from_graph(gig)
