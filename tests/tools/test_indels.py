"""
Tests for giglib.tools.indels: tree sequences whose coordinates are those of an
alignment (the reference coordinates)
"""

import json

import msprime
import numpy as np
import pytest
import tskit

import giglib as gigl
from giglib.tools import indels
from tests.gigutil import chain_with_marks

BASES = "ACGT"


def simple_ts():
    """
    Three haploid samples (0, 1, 2) with no recombination, and sequence length 20:
    a SNP at 2, a deletion at 5 (above the parent of 0), and an insertion at 12, which
    node 1 has with known bases, and node 2 has with unknown bases.
    """
    ts = msprime.sim_ancestry(3, sequence_length=20, ploidy=1, random_seed=5)
    tables = ts.dump_tables()
    tree = ts.first()
    site = tables.sites.add_row(position=2, ancestral_state="A")
    tables.mutations.add_row(site=site, node=0, derived_state="C")
    site = tables.sites.add_row(position=5, ancestral_state="ATCG")
    tables.mutations.add_row(site=site, node=tree.parent(0), derived_state="A---")
    site = tables.sites.add_row(position=12, ancestral_state="G---")
    tables.mutations.add_row(site=site, node=1, derived_state="GTTA")
    tables.mutations.add_row(site=site, node=2, derived_state="GNN-")
    tables.sort()
    tables.build_index()
    tables.compute_mutation_parents()
    return tables.tree_sequence()


def random_indel_ts(seed, *, num_samples=6, sequence_length=200, max_site_length=5):
    """
    A tree sequence with recombination, and sites spanning several reference coordinates, with random
    nested mutations: deletions, insertions (with known or unknown bases), and SNPs.
    Sites do not overlap, and do not cross tree boundaries.
    """
    rng = np.random.default_rng(seed)
    ts = msprime.sim_ancestry(
        num_samples,
        ploidy=1,
        sequence_length=sequence_length,
        recombination_rate=0.005,
        random_seed=seed,
    )
    tables = ts.dump_tables()
    end = 0
    for tree in ts.trees():
        position = max(int(tree.interval.left), end)
        while True:
            position += int(rng.integers(1, 15))
            length = int(rng.integers(1, max_site_length + 1))
            if position + length > tree.interval.right:
                break
            add_random_site(tables, tree, position, length, rng)
            end = position = position + length
    tables.sort()
    tables.build_index()
    tables.compute_mutation_parents()
    return tables.tree_sequence()


def add_random_site(tables, tree, position, length, rng):
    ancestral = "".join("-" if rng.random() < 0.3 else rng.choice(list(BASES)) for _ in range(length))
    site = tables.sites.add_row(position=position, ancestral_state=ancestral)
    nodes = [u for u in tree.nodes() if tree.parent(u) != tskit.NULL]
    chosen = rng.choice(nodes, size=min(3, len(nodes)), replace=False)
    # Times between each node and its parent: add the oldest first
    mutations = []
    for u in chosen:
        low, high = tree.time(u), tree.time(tree.parent(u))
        mutations.append((low + (high - low) * rng.uniform(0.1, 0.9), int(u)))
    state_above = {}  # (node, time) of the mutations added so far, with their states
    for time, u in sorted(mutations, reverse=True):
        inherited = ancestral
        v = u
        while v != tskit.NULL:  # the most recent older mutation above u (or at u)
            candidates = [(t, s) for (w, t), s in state_above.items() if w == v and t > time]
            if candidates:
                inherited = min(candidates)[1]
                break
            v = tree.parent(v)
        derived = mutate(inherited, rng)
        if derived != inherited:
            tables.mutations.add_row(site=site, node=u, derived_state=derived, time=time)
            state_above[(u, time)] = derived


def mutate(state, rng):
    state = list(state)
    j = int(rng.integers(len(state)))
    kind = rng.choice(["deletion", "insertion", "snp"])
    if kind == "deletion":
        for k in range(j, min(len(state), j + int(rng.integers(1, 3)))):
            state[k] = "-"
    elif state[j] == "-":  # insertion of a known or unknown base
        state[j] = rng.choice(list(BASES + "N"))
    else:
        state[j] = rng.choice([b for b in BASES if b != state[j]])
    return "".join(state)


def isolated_sample_ts(sites, *, sequence_length=6):
    """
    Samples 0 and 1 have parent 3 over the whole sequence, and sample 2 is isolated.
    Each site is (position, ancestral_state, [(node, derived_state), ...]), with the
    mutations listed oldest first.
    """
    tables = tskit.TableCollection(sequence_length=sequence_length)
    for _ in range(3):
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    tables.nodes.add_row(time=1)
    for child in (0, 1):
        tables.edges.add_row(left=0, right=sequence_length, parent=3, child=child)
    for position, ancestral, mutations in sites:
        site = tables.sites.add_row(position=position, ancestral_state=ancestral)
        for node, derived in mutations:
            tables.mutations.add_row(site=site, node=node, derived_state=derived)
    tables.sort()
    tables.build_index()
    tables.compute_mutation_parents()
    return tables.tree_sequence()


def coordinate_states(ts):
    """
    The state of each sample at each reference coordinate, decoded directly from the variants (with
    missing data as None), for comparing tree sequences without using alignments()
    """
    states = [[None] * int(ts.sequence_length) for _ in range(ts.num_samples)]
    for variant in ts.variants():
        position = int(variant.site.position)
        for i, genotype in enumerate(variant.genotypes):
            allele = variant.alleles[genotype] if genotype != tskit.MISSING_DATA else None
            for j in range(len(variant.site.ancestral_state)):
                states[i][position + j] = None if allele is None else allele[j]
    return states


def assert_haplotypes_match(gig, ts):
    # Check with a missing data character other than N, so that missing data is
    # distinguished from N alleles: this checks that every inserted base (including an
    # unknown one, N) is given by a mutation, as required by the insertions design note
    for missing in ("N", "?"):
        for u, row in zip(ts.samples(), indels.alignments(ts, missing_data_character=missing)):
            expected = row.replace("-", "")
            # A genome's length (from its iedges and mutations) excludes positions at the
            # end with neither, e.g. missing data in an isolated sample, so give the length
            # explicitly
            assert gig.sequence_length(u) <= len(expected)
            assert gig.haplotype(u, right=len(expected), missing_data_character=missing) == expected


class TestAlignments:
    def test_simple(self):
        assert indels.alignments(simple_ts()) == [
            "NNCNNA---NNNG---NNNN",
            "NNANNATCGNNNGTTANNNN",
            "NNANNA---NNNGNN-NNNN",
        ]

    def test_missing_data_character(self):
        rows = indels.alignments(simple_ts(), missing_data_character="?")
        assert rows[0] == "??C??A---???G---????"
        assert rows[2] == "??A??A---???GNN-????"  # N is an allele here, not missing data

    def test_single_character_sites_match_tskit(self):
        ts = msprime.sim_ancestry(4, sequence_length=50, recombination_rate=0.01, random_seed=1)
        ts = msprime.sim_mutations(ts, rate=0.05, random_seed=1)
        assert ts.num_sites > 0
        assert indels.alignments(ts) == list(ts.alignments(missing_data_character="N"))


class TestSplitSites:
    def test_single_character_sites_unchanged(self):
        ts = msprime.sim_ancestry(4, sequence_length=50, recombination_rate=0.01, random_seed=1)
        ts = msprime.sim_mutations(ts, rate=0.05, random_seed=1)
        split = indels.split_sites(ts)
        assert split.tables.sites == ts.tables.sites
        assert split.tables.mutations == ts.tables.mutations

    def test_split(self):
        split = indels.split_sites(simple_ts())
        assert split.num_sites == 1 + 4 + 4
        assert all(len(site.ancestral_state) == 1 for site in split.sites())
        # The deletion becomes 3 mutations, the known insertion 3, the unknown one 2
        assert split.num_mutations == 1 + 3 + 3 + 2

    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_genotypes_unchanged(self, seed):
        ts = random_indel_ts(seed)
        assert ts.num_sites > 5
        assert coordinate_states(indels.split_sites(ts)) == coordinate_states(ts)

    def test_isolated_sample_unchanged_coordinates(self):
        # A mutation above an isolated sample establishes its state at every reference
        # coordinate of the site
        ts = isolated_sample_ts([(0, "AC", [(2, "AT")])])
        assert coordinate_states(indels.split_sites(ts)) == coordinate_states(ts)
        assert indels.alignments(ts)[2] == "ATNNNN"


class TestFromTreeSequence:
    def test_simple(self):
        ts = simple_ts()
        gig = indels.from_tree_sequence(ts)
        assert_haplotypes_match(gig, ts)
        # The deletion is above node 3 (the parent of 0), so 3 has an iedge from 4 with
        # different coordinates in the child (from 6) and the parent (from 9)
        assert any(ie.child_left == 6 and ie.parent_left == 9 for ie in gig.iedges_for_child(3))
        # Positions without sites have unknown states, and the unknown inserted bases of node
        # 2 are the allele N (so they are mutations, not missing data)
        assert gig.haplotype(2) == "NNANNANNNGNNNNNN"

    @pytest.mark.parametrize("seed", range(1, 9))
    def test_random(self, seed):
        ts = random_indel_ts(seed)
        assert ts.num_trees > 1
        assert any(
            "-" in site.ancestral_state or any("-" in m.derived_state for m in site.mutations) for site in ts.sites()
        )
        gig = indels.from_tree_sequence(ts)
        assert_haplotypes_match(gig, ts)

    def test_no_gaps_matches_graph_from_tree_sequence(self):
        ts = msprime.sim_ancestry(4, sequence_length=50, recombination_rate=0.01, random_seed=1)
        ts = msprime.sim_mutations(ts, rate=0.05, random_seed=1)
        gig = indels.from_tree_sequence(ts)
        assert gig.tables.equals(gigl.Graph.from_tree_sequence(ts).tables, ignore_provenance=True)
        assert json.loads(gig.provenances[-1].record)["parameters"] == {
            "command": "indels.from_tree_sequence",
            "microsatellites": None,
        }

    def test_iedges_only_break_at_indels(self):
        # Reference coordinates where both child and parent have a gap don't break an iedge
        gig = indels.from_tree_sequence(simple_ts())
        assert len(gig.iedges_for_child(0)) == 1  # 0 and its parent 3 both lack 6-8 and 13-15


class TestEdgeCases:
    """
    Cases raised in review of the first version
    """

    def test_isolated_sample_unchanged_coordinates(self):
        ts = isolated_sample_ts([(0, "AC", [(2, "AT")])])
        gig = indels.from_tree_sequence(ts)
        assert gig.haplotype(2, right=6) == "ATNNNN"

    def test_isolated_sample_unknown_is_not_a_gap(self):
        # Sample 2 is isolated, with no mutation at the first site, whose ancestral state is
        # a gap. Its state there is unknown (not a gap), so the position is kept.
        ts = isolated_sample_ts([(0, "-", []), (1, "A", [(2, "C")])])
        assert indels.alignments(ts)[2] == "NCNNNN"
        gig = indels.from_tree_sequence(ts)
        assert gig.haplotype(2, right=6) == "NCNNNN"

    def test_node_not_in_a_tree_has_the_ancestral_gaps(self):
        # Node 3 is only in the second tree, so at the site in the first tree, whose
        # ancestral state has a gap (filled by an insertion in sample 0), it has the gap:
        # its positions in the second tree are one less than the reference coordinates
        tables = tskit.TableCollection(sequence_length=10)
        for time in (0, 0, 1, 2):
            tables.nodes.add_row(time=time, flags=tskit.NODE_IS_SAMPLE if time == 0 else 0)
        for child in (0, 1):
            tables.edges.add_row(left=0, right=5, parent=2, child=child)
            tables.edges.add_row(left=5, right=10, parent=3, child=child)
        site = tables.sites.add_row(position=1, ancestral_state="A-")
        tables.mutations.add_row(site=site, node=0, derived_state="AC")
        tables.sort()
        gig = indels.from_tree_sequence(tables.tree_sequence())
        iedges = {(ie.child, ie.parent): ie for ie in gig.iedges}
        assert (iedges[0, 3].child_left, iedges[0, 3].parent_left) == (5, 4)
        assert (iedges[1, 3].child_left, iedges[1, 3].parent_left) == (4, 4)
        assert gig.haplotype(0, right=3) == "NAC"
        assert gig.sequence_length(0) == 10
        assert gig.sequence_length(1) == 9

    def test_gaps_inherited_before_changing_parent(self):
        # A deletion at reference coordinate 2 is above node 2, the parent of samples 0
        # and 1 in the first tree. In the second tree, 0's parent is 3, which doesn't have
        # the deletion, so 0's positions there are one less than 3's
        tables = tskit.TableCollection(sequence_length=10)
        for time in (0, 0, 1, 2, 3):
            tables.nodes.add_row(time=time, flags=tskit.NODE_IS_SAMPLE if time == 0 else 0)
        tables.edges.add_row(left=0, right=5, parent=2, child=0)
        tables.edges.add_row(left=0, right=10, parent=2, child=1)
        tables.edges.add_row(left=0, right=10, parent=4, child=2)
        tables.edges.add_row(left=5, right=10, parent=3, child=0)
        tables.edges.add_row(left=5, right=10, parent=4, child=3)
        site = tables.sites.add_row(position=1, ancestral_state="AT")
        tables.mutations.add_row(site=site, node=2, derived_state="A-")
        tables.sort()
        gig = indels.from_tree_sequence(tables.tree_sequence())
        iedges = {(ie.child, ie.parent): ie for ie in gig.iedges}
        assert (iedges[0, 3].child_left, iedges[0, 3].parent_left) == (4, 5)
        assert (iedges[1, 2].child_left, iedges[1, 2].child_right) == (0, 9)  # no break: both lack 2
        assert [(ie.child_left, ie.parent_left) for ie in gig.iedges_for_child(2)] == [(0, 0), (2, 3)]
        assert gig.sequence_length(0) == 9
        assert gig.sequence_length(3) == 10

    def test_root_without_samples_has_the_ancestral_state(self):
        # In a tree sequence that isn't simplified, node 3's parent 4 is a root with no
        # samples below it: the ancestral state is still a mutation above it
        tables = tskit.TableCollection(sequence_length=10)
        for time in (0, 0, 1, 1, 2):
            tables.nodes.add_row(time=time, flags=tskit.NODE_IS_SAMPLE if time == 0 else 0)
        for child in (0, 1):
            tables.edges.add_row(left=0, right=10, parent=2, child=child)
        tables.edges.add_row(left=0, right=10, parent=4, child=3)
        tables.sites.add_row(position=5, ancestral_state="G")
        tables.sort()
        gig = indels.from_tree_sequence(tables.tree_sequence())
        assert gig.allele_at(3, 5) == "G"
        assert gig.allele_at(0, 5) == "G"

    def test_long_deletion(self):
        # A deletion of 2000 positions, as a single site, above sample 0
        ts = msprime.sim_ancestry(2, sequence_length=3000, ploidy=1, random_seed=1)
        tables = ts.dump_tables()
        site = tables.sites.add_row(position=500, ancestral_state="A" * 2000)
        tables.mutations.add_row(site=site, node=0, derived_state="A" + "-" * 1999)
        tables.sort()
        ts = tables.tree_sequence()
        gig = indels.from_tree_sequence(ts)
        assert_haplotypes_match(gig, ts)
        assert gig.sequence_length(0) == 1001

    def test_reference_sequence_ignored(self):
        tables = isolated_sample_ts([]).dump_tables()
        tables.reference_sequence.data = "ACGTAC"
        ts = tables.tree_sequence()
        assert ts.has_reference_sequence()
        assert indels.alignments(ts) == ["NNNNNN"] * 3
        gig = indels.from_tree_sequence(ts)
        assert [gig.haplotype(u, right=6) for u in ts.samples()] == ["NNNNNN"] * 3

    def test_unknown_reinsertion(self):
        # Ancestral A is deleted above node 3, and an unknown base reinserted above
        # sample 0, which must not inherit the A
        ts = isolated_sample_ts([(0, "A", [(3, "-"), (0, "N")])])
        assert indels.alignments(ts)[0] == "NNNNNN"
        gig = indels.from_tree_sequence(ts)
        assert_haplotypes_match(gig, ts)
        assert gig.allele_at(0, 0) == "N"

    def test_unknown_reinsertion_on_the_same_node(self):
        # The deletion and the unknown reinsertion are both above sample 0
        tables = isolated_sample_ts([]).dump_tables()
        site = tables.sites.add_row(position=0, ancestral_state="A")
        tables.mutations.add_row(site=site, node=0, derived_state="-", time=0.7)
        tables.mutations.add_row(site=site, node=0, derived_state="N", time=0.3)
        tables.sort()
        tables.build_index()
        tables.compute_mutation_parents()
        ts = tables.tree_sequence()
        assert indels.alignments(ts, missing_data_character="?")[0] == "N?????"
        gig = indels.from_tree_sequence(ts)
        assert_haplotypes_match(gig, ts)
        assert gig.allele_at(0, 0) == "N"

    def test_unknown_inserted_base_is_an_allele(self):
        # An unknown inserted base is the allele N, not missing data, in both the
        # alignment and the GIG, whatever the missing data character
        ts = simple_ts()
        row = indels.alignments(ts, missing_data_character="?")[2]
        assert row == "??A??A---???GNN-????"
        gig = indels.from_tree_sequence(ts)
        assert gig.haplotype(2, missing_data_character="?") == row.replace("-", "")

    def test_deleted_by_a_later_mutation_on_the_same_node(self):
        # AC becomes TC and then -C above the same node, so its first position is deleted
        tables = isolated_sample_ts([]).dump_tables()
        site = tables.sites.add_row(position=0, ancestral_state="AC")
        tables.mutations.add_row(site=site, node=0, derived_state="TC", time=0.8)
        tables.mutations.add_row(site=site, node=0, derived_state="-C", time=0.3)
        tables.sort()
        tables.build_index()
        tables.compute_mutation_parents()
        ts = tables.tree_sequence()
        assert indels.alignments(ts)[0] == "-CNNNN"
        gig = indels.from_tree_sequence(ts)
        assert gig.haplotype(0) == "CNNNN"


def round_trip(ts):
    """
    Convert ts (with reference coordinates) to a GIG and back, check the result, and
    return the GIG and the new tree sequence
    """
    gig = indels.from_tree_sequence(ts)
    return gig, gig_round_trip(gig)


def gig_round_trip(gig):
    """
    Convert a GIG to a tree sequence and back, check that the samples' haplotypes (and
    so sequence lengths) are unchanged, and return the tree sequence
    """
    new_ts = indels.to_tree_sequence(gig)
    samples = gig.tables.sample_nodes()
    # Each sample's alignment, with the gaps removed, is its haplotype in the GIG
    for u, row in zip(samples, indels.alignments(new_ts)):
        assert row.replace("-", "") == gig.haplotype(u)
    # ...and converting back gives the same haplotypes
    new_gig = indels.from_tree_sequence(new_ts)
    for u in samples:
        assert new_gig.haplotype(u) == gig.haplotype(u)
        assert new_gig.sequence_length(u) == gig.sequence_length(u)
    return new_ts


def tables_with_insertion():
    """
    A root (0) with samples 1 and 2 below it. Sample 1 inherits the root's genome, while
    sample 2 has 3 inserted bases (TTT) after its position 4
    """
    tables = gigl.Tables()
    root = tables.nodes.add_row(1)
    for _ in range(2):
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
    tables.iedges.add_row(1, root, child_right=10)
    tables.iedges.add_row(2, root, child_right=5)
    tables.iedges.add_row(2, root, child_left=8, child_right=13, parent_left=5, parent_right=10)
    for position, base in enumerate("ACGTACGTAC"):
        tables.mutations.add_row(root, position, base)
    for position in range(5, 8):
        tables.mutations.add_row(2, position, "T")
    tables.sort()
    return tables


class TestToTreeSequence:
    def test_provenance(self):
        tables = chain_with_marks((1, 2, 1.5))
        tables.provenances.add_row("{}", timestamp="2027")
        ts = indels.to_tree_sequence(tables.graph())
        assert (ts.provenance(0).timestamp, ts.provenance(0).record) == ("2027", "{}")
        assert json.loads(ts.provenance(1).record)["parameters"] == {
            "command": "indels.to_tree_sequence",
            "infinite_time": None,
        }

    def test_marks_left_out(self):
        ts = indels.to_tree_sequence(chain_with_marks((1, 2, 1.5)).graph())
        assert ts.num_mutations == 0
        assert indels.alignments(ts) == ["ACGT"]

    def test_infinite_time(self):
        # A root at time +inf needs a finite time in the tree sequence
        tables = gigl.Tables()
        root = tables.nodes.add_row(time=np.inf)
        for _ in range(2):
            u = tables.nodes.add_row(time=0, flags=gigl.NODE_IS_SAMPLE)
            tables.iedges.add_row(u, root, child_left=0, child_right=10)
        tables.sort()
        gig = tables.graph()
        with pytest.raises(ValueError, match="infinite_time"):
            indels.to_tree_sequence(gig)
        assert list(indels.to_tree_sequence(gig, infinite_time=1).nodes_time) == [1, 0, 0]

    @pytest.mark.parametrize("seed", range(1, 11))
    def test_no_indels_round_trip_exactly(self, seed):
        # The reference coordinates are the tree sequence's, including where a node is the
        # root of one tree but has a parent elsewhere
        ts = msprime.sim_ancestry(6, sequence_length=300, recombination_rate=2e-3, population_size=1, random_seed=seed)
        ts = msprime.sim_mutations(ts, rate=5e-3, random_seed=seed)
        assert ts.num_trees > 1
        new_ts = indels.to_tree_sequence(gigl.Graph.from_tree_sequence(ts))
        assert new_ts.sequence_length == ts.sequence_length
        assert indels.alignments(new_ts) == indels.alignments(ts)

    @pytest.mark.parametrize("seed", [*range(1, 13), 24, 161])
    def test_random_round_trip(self, seed):
        # (seed 24 has roots that are absent from some trees, and seed 161 an insertion at
        # the end of an internal node's recorded genome, which only its child reveals)
        round_trip(random_indel_ts(seed))

    def test_simple_round_trip(self):
        gig, new_ts = round_trip(simple_ts())
        rows = indels.alignments(new_ts)
        # Sample 0 has the deletion (gaps), and the other samples gaps at the reference
        # coordinates of the insertion that only sample 1 (with known bases) and sample 2 have
        assert "---" in rows[0]
        assert rows[1].replace("-", "") == gig.haplotype(1)

    def test_insertion(self):
        new_ts = indels.to_tree_sequence(tables_with_insertion().graph())
        assert new_ts.sequence_length == 13
        assert indels.alignments(new_ts) == ["ACGTA---CGTAC", "ACGTATTTCGTAC"]

    def test_local_root_is_colinear(self):
        # A sample with no parent at positions 5 to 7, between iedges that leave room for
        # them, is the root of a tree there (as in a tree sequence), not an insertion
        tables = gigl.Tables()
        root = tables.nodes.add_row(1)
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
        tables.iedges.add_row(1, root, child_right=10)
        tables.iedges.add_row(2, root, child_right=5)
        tables.iedges.add_row(2, root, child_left=8, child_right=10)
        for position, base in enumerate("ACGTACGTAC"):
            tables.mutations.add_row(root, position, base)
        tables.mutations.add_row(2, 6, "G")
        tables.sort()
        new_ts = indels.to_tree_sequence(tables.graph())
        assert new_ts.sequence_length == 10
        assert indels.alignments(new_ts) == ["ACGTACGTAC", "ACGTANGNAC"]

    def test_missing_data_is_unknown(self):
        tables = tables_with_insertion()
        tables.mutations.clear()  # no known bases at all
        new_ts = indels.to_tree_sequence(tables.graph())
        assert indels.alignments(new_ts) == ["NNNNN---NNNNN", "NNNNNNNNNNNNN"]

    def test_nested_insertion_before_an_inherited_insertion(self):
        # Node 1 inserts a base between the root's positions 0 and 1, and its child 2 (with
        # a higher ID) inserts a base just before the one that it inherits from node 1
        tables = gigl.Tables()
        tables.nodes.add_row(2)  # 0: root
        tables.nodes.add_row(1)  # 1
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)  # 2
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)  # 3: has the root's genome
        tables.iedges.add_row(1, 0, child_right=1)
        tables.iedges.add_row(1, 0, child_left=2, child_right=3, parent_left=1, parent_right=2)
        tables.iedges.add_row(2, 1, child_right=1)
        tables.iedges.add_row(2, 1, child_left=2, child_right=4, parent_left=1, parent_right=3)
        tables.iedges.add_row(3, 0, child_right=2)
        for position, base in enumerate("AC"):
            tables.mutations.add_row(0, position, base)
        tables.mutations.add_row(1, 1, "G")
        tables.mutations.add_row(2, 1, "T")
        tables.sort()
        new_ts = gig_round_trip(tables.graph())
        assert indels.alignments(new_ts) == ["ATGC", "A--C"]

    def test_isolated_sample_with_unknown_base(self):
        # A mutation to N above an isolated sample is a known allele, not missing data
        tables = gigl.Tables()
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
        tables.mutations.add_row(0, 0, "N")
        gig = tables.graph()
        gig_round_trip(gig)
        tables = tables_with_insertion()  # (here, another node means the site exists anyway)
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
        tables.mutations.add_row(3, 0, "N")
        tables.sort()
        gig_round_trip(tables.graph())

    def test_roots_that_do_not_share_coordinates(self):
        # A sample inherits position 0 of two roots, one after the other, so the roots
        # can't both have the root coordinate 0: an error, rather than an insertion
        tables = gigl.Tables()
        tables.nodes.add_row(1)
        tables.nodes.add_row(1)
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
        tables.iedges.add_row(2, 0, child_right=1)
        tables.iedges.add_row(2, 1, child_left=1, child_right=2, parent_left=0, parent_right=1)
        with pytest.raises(ValueError, match="roots that do not share coordinates"):
            indels.to_tree_sequence(tables.graph())

    @pytest.mark.parametrize("allele", ["AC", "", "-", "\0"])
    def test_unsupported_allele(self, allele):
        tables = tables_with_insertion()
        tables.mutations.add_row(1, 3, allele)
        tables.sort()
        with pytest.raises(ValueError, match="single character"):
            indels.to_tree_sequence(tables.graph())

    def test_inversion(self):
        tables = gigl.Tables()
        tables.nodes.add_row(1)
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
        tables.iedges.add_row(1, 0, child_right=10, parent_left=10, parent_right=0)
        with pytest.raises(ValueError, match="inversions are not supported"):
            indels.to_tree_sequence(tables.graph())

    def test_multiple_chromosomes(self):
        tables = tables_with_insertion()
        tables.mutations.add_row(1, 0, "A", chromosome=1)
        tables.sort()
        with pytest.raises(ValueError, match="one chromosome"):
            indels.to_tree_sequence(tables.graph())

    def test_duplication(self):
        tables = gigl.Tables()
        tables.nodes.add_row(1)
        tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
        tables.iedges.add_row(1, 0, child_right=10)
        tables.iedges.add_row(1, 0, child_left=10, child_right=15, parent_left=5, parent_right=10)
        with pytest.raises(ValueError, match="not in the same order"):
            indels.to_tree_sequence(tables.graph())


class TestErrors:
    @staticmethod
    def ts_with_sites(sites, *, recombination_rate=0):
        ts = msprime.sim_ancestry(3, sequence_length=20, ploidy=1, recombination_rate=recombination_rate, random_seed=5)
        tables = ts.dump_tables()
        for position, ancestral, derived in sites:
            site = tables.sites.add_row(position=position, ancestral_state=ancestral)
            tables.mutations.add_row(site=site, node=0, derived_state=derived)
        tables.sort()
        return tables.tree_sequence()

    @pytest.mark.parametrize("function", [indels.from_tree_sequence, indels.alignments, indels.split_sites])
    def test_unequal_allele_lengths(self, function):
        with pytest.raises(ValueError, match="same length"):
            function(self.ts_with_sites([(5, "ATCG", "A")]))

    def test_loci_values_must_fit_in_32_bits(self):
        fits = indels._as_int32([-(2**31), 2**31 - 1])
        assert fits.dtype == np.int32
        assert fits.tolist() == [-(2**31), 2**31 - 1]
        with pytest.raises(ValueError, match="32 bits"):
            indels._as_int32([2**31])
        with pytest.raises(ValueError, match="32 bits"):
            indels._as_int32([-(2**31) - 1])

    def test_overlapping_sites(self):
        with pytest.raises(ValueError, match="overlaps"):
            indels.from_tree_sequence(self.ts_with_sites([(5, "ATCG", "A---"), (7, "C", "G")]))

    def test_beyond_end(self):
        with pytest.raises(ValueError, match="beyond the end"):
            indels.from_tree_sequence(self.ts_with_sites([(18, "ATCG", "A---")]))

    def test_crosses_tree_boundary(self):
        ts = msprime.sim_ancestry(3, sequence_length=20, ploidy=1, recombination_rate=0.1, random_seed=5)
        boundary = int(ts.first().interval.right)
        assert boundary < 20
        tables = ts.dump_tables()
        site = tables.sites.add_row(position=boundary - 1, ancestral_state="AT")
        tables.mutations.add_row(site=site, node=0, derived_state="A-")
        tables.sort()
        with pytest.raises(ValueError, match="crosses a tree boundary"):
            indels.from_tree_sequence(tables.tree_sequence())


def with_sample_loci(ts, microsatellites):
    """
    The GIG and the microsatellite loci from _from_tree_sequence_with_microsatellite_loci,
    with the loci of each sample as a list of (start, unit_length, num_units) tuples
    """
    gig, (samples, unit_lengths, reference, offsets, num_units) = indels._from_tree_sequence_with_microsatellite_loci(
        ts, microsatellites
    )
    loci = {
        int(u): list(zip((reference + offsets[i]).tolist(), unit_lengths.tolist(), num_units[i].tolist()))
        for i, u in enumerate(samples)
    }
    return gig, loci


class TestMicrosatellites:
    def tree_sequence(self, *, indel=False):
        # Microsatellites at 5 (2 repeats, but 4 in sample 0) and 12 (3 repeats), and
        # optionally an indel at 8, deleting two positions in sample 1
        ts = msprime.sim_ancestry(2, sequence_length=20, population_size=100, random_seed=1)
        tables = ts.dump_tables()
        tables.sites.add_row(position=5, ancestral_state="2")
        tables.mutations.add_row(site=0, node=0, derived_state="4")
        if indel:
            tables.sites.add_row(position=8, ancestral_state="AAA")
            tables.mutations.add_row(site=1, node=1, derived_state="A--")
        tables.sites.add_row(position=12, ancestral_state="3")
        tables.sort()
        return tables.tree_sequence()

    def test_repeats_and_loci(self):
        # The GIG's haplotypes have the repeats at the positions given by the loci
        ts = self.tree_sequence()
        gig, loci = with_sample_loci(ts, {5: "AT", 12: "CAG"})
        assert gig.tables.equals(
            indels.from_tree_sequence(ts, microsatellites={5: "AT", 12: "CAG"}).tables, ignore_timestamps=True
        )
        # Sample 0's first microsatellite has 4 repeats of AT (8 positions, for 1 position of
        # the tree sequence), so its second starts 7 positions later than in the tree sequence
        assert loci[0] == [(5, 2, 4), (19, 3, 3)]
        assert loci[1] == [(5, 2, 2), (15, 3, 3)]
        for u, sample_loci in loci.items():
            for (start, unit_length, num_units), motif in zip(sample_loci, ["AT", "CAG"]):
                assert gig.haplotype(u)[start : start + unit_length * num_units] == motif * num_units
            assert gig.sequence_length(u) == 20 - 2 + sum(unit * n for _, unit, n in sample_loci)

    def test_repeat_ancestors(self):
        # An extra node at time +inf for each microsatellite, in order, with one unit
        gig = indels.from_tree_sequence(self.tree_sequence(), microsatellites={5: "AT", 12: "CAG"})
        at, cag = len(gig.nodes) - 2, len(gig.nodes) - 1
        assert gig.nodes[at].time == gig.nodes[cag].time == np.inf
        assert gig.haplotype(at) == "AT"
        assert gig.haplotype(cag) == "CAG"
        assert gig.nodes[at].metadata == {
            "microsatellites": [{"left": 0, "right": 2, "position": 5, "motif": "AT", "unit_length": 2}]
        }
        assert gig.nodes[cag].metadata == {
            "microsatellites": [{"left": 0, "right": 3, "position": 12, "motif": "CAG", "unit_length": 3}]
        }

    def test_repeats_are_homologous(self):
        # Sample 0 has 4 repeats of AT at 5, where sample 1 has 2: the 2 it gained are
        # copies of the same unit, so every position of its repeats has a homologue in
        # sample 1, as do those of the repeats of CAG (3 in each, so with no gaps)
        gig = indels.from_tree_sequence(self.tree_sequence(), microsatellites={5: "AT", 12: "CAG"})
        homology = gig.find_homology(0, 1, mode="closest_homologues_of_u")
        found = {x for h in homology for x in range(h.u.left, h.u.right)}
        assert set(range(5, 13)) <= found  # AT x 4
        assert set(range(19, 28)) <= found  # CAG x 3
        # The gained repeats' closest homologues are sample 1's repeats, through the unit
        # ancestor
        gained = [h for h in homology if 9 <= h.u.left < 13]
        assert {h.mrca for h in gained} == {len(gig.nodes) - 2}  # the repeat ancestor of AT
        assert {h.v.left for h in gained} == {5, 7}

    @pytest.mark.parametrize("mutated", [True, False])
    def test_isolated_sample(self, mutated):
        # Sample 3 is isolated (with no edges): with a mutation at the microsatellite at 12
        # (from 3 repeats to 2) it has 2 repeats of CAG, both from the repeat ancestor of CAG;
        # without one, its state there is unknown, so it has none
        tables = self.tree_sequence().dump_tables()
        tables.edges.replace_with(tables.edges[tables.edges.child != 3])
        if mutated:
            site = next(i for i, site in enumerate(tables.sites) if site.position == 12)
            tables.mutations.add_row(site=site, node=3, derived_state="2")
        tables.sort()
        gig = indels.from_tree_sequence(tables.tree_sequence(), microsatellites={5: "AT", 12: "CAG"})
        cag_ancestor = len(gig.nodes) - 1
        units = [ie for ie in gig.iedges if ie.child == 3 and ie.parent == cag_ancestor]
        if mutated:
            assert "CAGCAG" in gig.haplotype(3)
            assert "CAGCAGCAG" not in gig.haplotype(3)
            assert len(units) == 2
        else:
            assert "CAG" not in gig.haplotype(3)
            assert units == []

    def test_unit_lengths(self):
        # Without motifs, the repeats are of unknown bases
        ts = self.tree_sequence()
        gig = indels.from_tree_sequence(ts, microsatellites={5: 2, 12: 3})
        assert gig.haplotype(len(gig.nodes) - 2) == "NN"
        assert gig.haplotype(len(gig.nodes) - 1) == "NNN"
        assert gig.sequence_length(0) == 20 - 2 + 2 * 4 + 3 * 3
        _, loci = with_sample_loci(ts, {5: 2, 12: 3})
        assert loci == with_sample_loci(ts, {5: "AT", 12: "CAG"})[1]

    def test_with_an_indel(self):
        # Sample 1 has 2 repeats at 5 (so 4 fewer positions than sample 0) and a deletion of
        # 2 positions at 8, so its second microsatellite starts 6 positions earlier than
        # sample 0's
        ts = self.tree_sequence(indel=True)
        gig, loci = with_sample_loci(ts, {5: "AT", 12: "CAG"})
        assert loci[0] == [(5, 2, 4), (19, 3, 3)]
        assert loci[1] == [(5, 2, 2), (13, 3, 3)]
        assert gig.haplotype(0)[15:18] == "AAA"
        assert gig.haplotype(1)[11] == "A"
        assert gig.haplotype(1)[13:22] == "CAGCAGCAG"
        assert gig.sequence_length(1) == gig.sequence_length(0) - 4 - 2

    def test_no_site_is_ordinary_sequence(self):
        # A microsatellite at 15 has no site (it has no mutations), so is left as it is
        ts = self.tree_sequence()
        gig = indels.from_tree_sequence(ts, microsatellites={5: "AT", 12: "CAG", 15: "GA"})
        assert gig.tables.equals(
            indels.from_tree_sequence(ts, microsatellites={5: "AT", 12: "CAG"}).tables, ignore_timestamps=True
        )
        _, loci = with_sample_loci(ts, {5: "AT", 12: "CAG", 15: "GA"})
        assert loci[0] == [(5, 2, 4), (19, 3, 3)]

    def test_alleles_must_be_numbers(self):
        ts = self.tree_sequence(indel=True)
        with pytest.raises(ValueError, match="must be numbers of repeats"):
            indels.from_tree_sequence(ts, microsatellites={8: "A"})

    def test_site_positions_must_be_integers(self):
        tables = self.tree_sequence().dump_tables()
        tables.sites.add_row(position=7.5, ancestral_state="A")
        tables.sort()
        with pytest.raises(ValueError, match="Site positions must be integers"):
            indels.from_tree_sequence(tables.tree_sequence(), microsatellites={5: "AT", 7: "AT"})
