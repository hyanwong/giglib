import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

import giglib as gigl
from giglib.tools import genome_map
from giglib.tools.simulation.microsatellites_forward import Loci

matplotlib.use("Agg")


def loci_with_centromere():
    # Two genomes, with loci of unit lengths 2, 10 (the centromere) and 3
    arrays = {0: ([100, 200, 500], [5, 10, 4]), 1: ([100, 210, 520], [6, 11, 4])}
    return Loci([2, 10, 3], arrays, centromere=1)


class TestFeatures:
    def test_with_centromere(self):
        features = genome_map.features(loci_with_centromere(), 1)
        assert features["microsatellite"][0].tolist() == [100, 520]
        assert features["microsatellite"][1].tolist() == [112, 532]
        assert features["centromere"][0].tolist() == [210]
        assert features["centromere"][1].tolist() == [320]

    def test_without_centromere(self):
        loci = Loci([2, 3], {0: ([100, 500], [5, 4])})
        features = genome_map.features(loci, 0)
        assert list(features) == ["microsatellite"]
        assert features["microsatellite"][1].tolist() == [110, 512]


class TestPlotGenome:
    def test_draws_each_kind(self):
        ax = genome_map.plot_genome(1000, genome_map.features(loci_with_centromere(), 0))
        # The bar (in two pieces, either side of the centromere), then one collection for
        # each kind of feature
        assert len(ax.collections) == 3
        assert [len(c.get_paths()) for c in ax.collections] == [2, 2, 1]
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ["microsatellite", "centromere"]
        assert ax.get_xlim() == (0, 1000)

    def test_bar_narrows_at_the_centromere(self):
        ax = genome_map.plot_genome(1000, {"centromere": ([200], [300])})
        bar = ax.collections[0]
        assert [(p.vertices[:, 0].min(), p.vertices[:, 0].max()) for p in bar.get_paths()] == [(0, 200), (300, 1000)]

    def test_zoomed(self):
        ax = genome_map.plot_genome(1000, genome_map.features(loci_with_centromere(), 0), left=150, right=350)
        assert ax.get_xlim() == (150, 350)
        # Every feature is drawn, not only those shown, so the plot can be panned
        assert [len(c.get_paths()) for c in ax.collections] == [2, 2, 1]

    def test_other_kinds_and_colours(self):
        features = {"exon": ([10, 50], [20, 60]), "centromere": ([30], [40])}
        ax = genome_map.plot_genome(100, features, colours={"exon": "red"})
        exon, centromere = ax.collections[1:]
        assert matplotlib.colors.same_color(exon.get_facecolor()[0], "red")
        assert matplotlib.colors.same_color(centromere.get_facecolor()[0], genome_map.COLOURS["centromere"])

    def test_more_kinds_than_colours(self):
        # The colour cycle repeats, rather than running out
        num_colours = len(plt.rcParams["axes.prop_cycle"].by_key()["color"])
        features = {f"kind {i}": ([i], [i + 1]) for i in range(num_colours + 2)}
        ax = genome_map.plot_genome(100, features)
        assert len(ax.collections) == 1 + num_colours + 2

    def test_without_legend(self):
        ax = genome_map.plot_genome(1000, genome_map.features(loci_with_centromere(), 0), legend=False)
        assert ax.get_legend() is None

    def test_no_features(self):
        ax = genome_map.plot_genome(100, {})
        assert len(ax.collections) == 1
        assert ax.get_legend() is None

    def test_given_axes(self):
        _, ax = plt.subplots()
        assert genome_map.plot_genome(100, {}, ax=ax) is ax

    @pytest.mark.parametrize(
        ("length", "features", "kwargs", "match"),
        [
            (0, {}, {}, "positive length"),
            (100, {}, {"left": 50, "right": 50}, "left must be less than right"),
            (100, {"exon": ([10, 20], [15])}, {}, "as many ends as starts"),
            (100, {"exon": (np.array([10]), np.array([10]))}, {}, "end after it starts"),
        ],
    )
    def test_bad_arguments(self, length, features, kwargs, match):
        with pytest.raises(ValueError, match=match):
            genome_map.plot_genome(length, features, **kwargs)


def graph(*iedges):
    """
    A root (node 0, time 1) and two samples (nodes 1 and 2, time 0), with the given iedges
    from the root, as (child, child_left, child_right, parent_left, parent_right)
    """
    tables = gigl.Tables()
    tables.nodes.add_row(1)
    tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
    tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
    for child, child_left, child_right, parent_left, parent_right in iedges:
        tables.iedges.add_row(
            child,
            0,
            child_left=child_left,
            child_right=child_right,
            parent_left=parent_left,
            parent_right=parent_right,
        )
    tables.sort()
    return tables.graph()


def as_lists(features):
    return {kind: list(zip(starts.tolist(), ends.tolist())) for kind, (starts, ends) in features.items()}


class TestComparedWith:
    def test_inversion_relative_to_an_ancestor(self):
        gig = graph((1, 0, 10, 0, 10), (1, 10, 20, 20, 10), (1, 20, 30, 20, 30))
        assert as_lists(genome_map.compared_with(gig, 1, 0)) == {"reversed": [(10, 20)], "unmatched": []}

    def test_inversion_relative_to_another_sample(self):
        gig = graph((1, 0, 10, 0, 10), (1, 10, 20, 20, 10), (1, 20, 30, 20, 30), (2, 0, 30, 0, 30))
        assert as_lists(genome_map.compared_with(gig, 1, 2)) == {"reversed": [(10, 20)], "unmatched": []}
        assert as_lists(genome_map.compared_with(gig, 2, 1)) == {"reversed": [(10, 20)], "unmatched": []}

    def test_insertion(self):
        # Genome 1 has 5 new positions, 10 to 15, inherited from no one
        gig = graph((1, 0, 10, 0, 10), (1, 15, 25, 10, 20), (2, 0, 20, 0, 20))
        assert as_lists(genome_map.compared_with(gig, 1, 2)) == {"reversed": [], "unmatched": [(10, 15)]}
        # In genome 2's coordinates, the insertion is a point, so nothing is unmatched
        assert as_lists(genome_map.compared_with(gig, 2, 1)) == {"reversed": [], "unmatched": []}

    def test_deletion_in_the_other(self):
        # Genome 2 has lost the root's positions 5 to 10
        gig = graph((1, 0, 20, 0, 20), (2, 0, 5, 0, 5), (2, 5, 15, 10, 20))
        assert as_lists(genome_map.compared_with(gig, 1, 2)) == {"reversed": [], "unmatched": [(5, 10)]}

    def test_with_itself(self):
        gig = graph((1, 0, 10, 0, 10), (1, 10, 20, 20, 10))
        assert as_lists(genome_map.compared_with(gig, 1, 1)) == {"reversed": [], "unmatched": []}

    def test_same_arrangement(self):
        gig = graph((1, 0, 20, 0, 20), (2, 0, 20, 0, 20))
        assert as_lists(genome_map.compared_with(gig, 1, 2)) == {"reversed": [], "unmatched": []}

    def test_drawn_on_a_genome_map(self):
        gig = graph((1, 0, 10, 0, 10), (1, 10, 20, 20, 10), (1, 25, 35, 20, 30))
        ax = genome_map.plot_genome(gig.sequence_length(1), genome_map.compared_with(gig, 1, 0))
        assert [len(c.get_paths()) for c in ax.collections] == [1, 1, 1]


class TestPainted:
    def test_one_founder(self):
        gig = graph((1, 0, 20, 0, 20))
        assert as_lists(genome_map.painted(gig, 1, [0])) == {0: [(0, 20)]}

    def test_crossover(self):
        # Genome 3 inherits positions 0-8 from founder 1, and 8-20 from founder 2
        tables = gigl.Tables()
        for t in (2, 1, 1, 0):
            tables.nodes.add_row(t)
        tables.iedges.add_row(1, 0, child_right=20)
        tables.iedges.add_row(2, 0, child_right=20)
        tables.iedges.add_row(3, 1, child_right=8)
        tables.iedges.add_row(3, 2, child_left=8, child_right=20)
        tables.sort()
        gig = tables.graph()
        assert as_lists(genome_map.painted(gig, 3, [1, 2])) == {1: [(0, 8)], 2: [(8, 20)]}
        # Painted by an older ancestor of both founders, all of genome 3 descends from it
        assert as_lists(genome_map.painted(gig, 3, [0])) == {0: [(0, 20)]}

    def test_founder_painted_by_itself(self):
        gig = graph((1, 0, 20, 0, 20), (2, 0, 20, 0, 20))
        assert as_lists(genome_map.painted(gig, 1, [1, 2])) == {1: [(0, 20)]}

    def test_new_material_not_painted(self):
        gig = graph((1, 0, 10, 0, 10), (1, 15, 25, 10, 20))
        assert as_lists(genome_map.painted(gig, 1, [0])) == {0: [(0, 10), (15, 25)]}

    def test_drawn_with_founder_ids_in_the_legend(self):
        gig = graph((1, 0, 20, 0, 20))
        ax = genome_map.plot_genome(20, genome_map.painted(gig, 1, [0]))
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ["0"]
