import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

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
        # The bar, then one collection for each kind of feature
        assert len(ax.collections) == 3
        assert [len(c.get_paths()) for c in ax.collections] == [1, 2, 1]
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ["microsatellite", "centromere"]
        assert ax.get_xlim() == (0, 1000)

    def test_zoomed(self):
        ax = genome_map.plot_genome(1000, genome_map.features(loci_with_centromere(), 0), left=150, right=350)
        assert ax.get_xlim() == (150, 350)
        # Every feature is drawn, not only those shown, so the plot can be panned
        assert [len(c.get_paths()) for c in ax.collections] == [1, 2, 1]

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
