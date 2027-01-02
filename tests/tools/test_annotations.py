import numpy as np
import pytest
import tskit

import giglib
from giglib.tools import annotations
from giglib.tools.simulation.transposable_elements_forward import DTWF_TE_mark_sim


def gig_with_anchor(*features, reversed_child=False):
    # An anchor at time +inf with a 20 base genome, recording the given features as
    # (left, right), and a child that inherits all of it at 100 to 120 (reversed if asked)
    tables = giglib.Tables()
    anchor = tables.nodes.add_row(
        time=np.inf,
        metadata={"things": [{"left": left, "right": right, "name": i} for i, (left, right) in enumerate(features)]},
    )
    child = tables.nodes.add_row(time=0, flags=tskit.NODE_IS_SAMPLE)
    parent_left, parent_right = (20, 0) if reversed_child else (0, 20)
    tables.iedges.add_row(
        child, anchor, child_left=100, child_right=120, parent_left=parent_left, parent_right=parent_right
    )
    tables.sort()
    return tables.graph(), anchor, child


class TestAnchored:
    def test_features(self):
        gig, anchor, _ = gig_with_anchor((10, 15), (2, 4))
        assert annotations.anchored(gig, "things") == [
            annotations.Anchor(anchor, 2, 4, 0, {"left": 2, "right": 4, "name": 1}),
            annotations.Anchor(anchor, 10, 15, 0, {"left": 10, "right": 15, "name": 0}),
        ]

    def test_empty_list(self):
        gig, _, _ = gig_with_anchor()
        assert annotations.anchored(gig, "things") == []

    def test_not_recorded(self):
        gig, _, _ = gig_with_anchor((2, 4))
        with pytest.raises(ValueError, match="records no features under 'other'"):
            annotations.anchored(gig, "other")

    def test_empty_interval(self):
        gig, _, _ = gig_with_anchor((4, 4))
        with pytest.raises(ValueError, match="left < right"):
            annotations.anchored(gig, "things")


class TestDescent:
    def test_pieces(self):
        gig, _, child = gig_with_anchor((2, 4), (10, 15))
        features = annotations.anchored(gig, "things")
        found = annotations.descent(gig, features, nodes=[child])
        assert [[(d.segment.left, d.segment.right) for d in pieces] for pieces in found[child]] == [
            [(102, 104)],
            [(110, 115)],
        ]

    def test_reversed(self):
        # The anchor's position 0 is at 119 in the child
        gig, _, child = gig_with_anchor((2, 4), reversed_child=True)
        (pieces,) = annotations.descent(gig, annotations.anchored(gig, "things"), nodes=[child])[child]
        assert [(d.segment.left, d.segment.right) for d in pieces] == [(116, 118)]
        assert sorted(pieces[0].to_node.inverse().interval(116, 118)) == [2, 4]

    def test_overlapping_features(self):
        gig, _, child = gig_with_anchor((2, 8), (5, 12))
        found = annotations.descent(gig, annotations.anchored(gig, "things"), nodes=[child])
        assert [[(d.segment.left, d.segment.right) for d in pieces] for pieces in found[child]] == [
            [(102, 108)],
            [(105, 112)],
        ]

    def test_genome_without_the_features(self):
        gig, _, _ = gig_with_anchor((2, 4))
        other = 5  # (not a node of the GIG, so inherits nothing)
        assert annotations.descent(gig, annotations.anchored(gig, "things"), nodes=[other]) == {other: [[]]}

    def test_keep(self):
        # A callback that keeps only the second feature, so the first ends at the anchor
        gig, anchor, child = gig_with_anchor((2, 4), (10, 15))
        found = annotations.descent(
            gig,
            annotations.anchored(gig, "things"),
            keep=lambda node, pieces: pieces if node == anchor else [p for p in pieces if p[0] == 1],
        )
        assert [len(pieces) for pieces in found[anchor]] == [1, 1]
        assert [len(pieces) for pieces in found[child]] == [0, 1]

    def test_only_the_genomes_asked_for(self):
        gig, anchor, child = gig_with_anchor((2, 4))
        found = annotations.descent(gig, annotations.anchored(gig, "things"), nodes=[child])
        assert list(found) == [child]

    def test_other_chromosome(self):
        # A child that inherits the anchor's genome onto its chromosome 1
        tables = giglib.Tables()
        anchor = tables.nodes.add_row(time=np.inf, metadata={"things": [{"left": 2, "right": 4}]})
        child = tables.nodes.add_row(time=0, flags=tskit.NODE_IS_SAMPLE)
        tables.iedges.add_row(
            child, anchor, child_left=0, child_right=20, parent_left=0, parent_right=20, child_chromosome=1
        )
        gig = tables.graph()
        (pieces,) = annotations.descent(gig, annotations.anchored(gig, "things"))[child]
        assert [(d.segment.left, d.segment.right, d.segment.chromosome) for d in pieces] == [(2, 4, 1)]


def test_keep_only_a_feature():
    # keep_intervals() from the anchor keeps every copy of the feature, and nothing else
    sim = DTWF_TE_mark_sim(30, [100, 500], transposition_rate=0.1, mutation_rate=0, min_chain_length=60, max_gap=5)
    gig = sim.run(num_diploids=5, seq_lens=[1000], gens=20, random_seed=1)
    (element,) = annotations.anchored(gig, "transposable_elements")
    samples = [int(u) for u in gig.sample_nodes().ids]
    tables = gig.tables.copy()
    tables.keep_intervals(element.node, [(element.left, element.right)])
    kept = tables.graph()
    for u in samples:
        (pieces,) = annotations.descent(gig, [element], nodes=[u])[u]
        expected = {x for d in pieces for x in range(d.segment.left, d.segment.right)}
        assert {x for ie in kept.iedges if ie.child == u for x in range(ie.child_left, ie.child_right)} == expected
