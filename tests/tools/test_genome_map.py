import matplotlib
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
import pytest

import giglib as gigl
from giglib.tools import genome_map
from giglib.tools.simulation.microsatellites_forward import Loci

matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def _close_figures():
    # Each test draws figures, which pyplot keeps open until closed
    yield
    plt.close("all")


def loci_with_centromere():
    # Two genomes, with loci of unit lengths 2, 10 (the centromere) and 3
    arrays = {0: ([100, 200, 500], [5, 10, 4]), 1: ([100, 210, 520], [6, 11, 4])}
    return Loci([2, 10, 3], arrays, centromere=1)


class TestFeatures:
    def test_with_centromere(self):
        features = genome_map.features(loci_with_centromere(), 1)
        microsatellites = features["microsatellite"]
        assert list(microsatellites) == ["2 bp repeat", "3 bp repeat"]
        starts, ends, shade = microsatellites["2 bp repeat"]
        assert (starts.tolist(), ends.tolist(), shade) == ([100], [112], genome_map.unit_shade(2))
        starts, ends, shade = microsatellites["3 bp repeat"]
        assert (starts.tolist(), ends.tolist(), shade) == ([520], [532], genome_map.unit_shade(3))
        assert features["centromere"][0].tolist() == [210]
        assert features["centromere"][1].tolist() == [320]

    def test_longer_units_darker(self):
        assert float(genome_map.unit_shade(3)) < float(genome_map.unit_shade(2))
        assert genome_map.unit_shade(6) == genome_map.unit_shade(10)

    def test_without_centromere(self):
        loci = Loci([2, 2], {0: ([100, 500], [5, 4])})
        features = genome_map.features(loci, 0)
        assert list(features) == ["microsatellite"]
        assert features["microsatellite"]["2 bp repeat"][1].tolist() == [110, 508]


class TestPlotGenome:
    def test_draws_each_kind(self):
        ax = genome_map.plot_genome(1000, genome_map.features(loci_with_centromere(), 0))
        # The bar (in two pieces, either side of the centromere), then one collection for
        # each kind of feature: the microsatellites with each length of unit, then the
        # centromere
        assert [len(c.get_paths()) for c in ax.collections] == [2, 1, 1, 1]
        # The microsatellites are a group, with their kinds listed under it
        legend = [t.get_text() for t in ax.get_legend().get_texts()]
        assert legend == ["microsatellite", "   2 bp repeat", "   3 bp repeat", "centromere"]
        assert ax.get_xlim() == (0, 1000)

    def test_white_bar(self):
        ax = genome_map.plot_genome(100, {})
        assert matplotlib.colors.same_color(ax.collections[0].get_facecolor()[0], "white")

    def test_own_colour(self):
        ax = genome_map.plot_genome(100, {"repeat": ([10, 50], [20, 60], "red")})
        assert matplotlib.colors.same_color(ax.collections[1].get_facecolor()[0], "red")
        # Overridden by colours
        ax = genome_map.plot_genome(100, {"repeat": ([10, 50], [20, 60], "red")}, colours={"repeat": "blue"})
        assert matplotlib.colors.same_color(ax.collections[1].get_facecolor()[0], "blue")

    def test_own_colour_of_a_built_in_kind(self):
        # A feature's own colour takes precedence over the default for its kind (COLOURS)
        ax = genome_map.plot_genome(100, {"centromere": ([20], [30], "red")})
        assert matplotlib.colors.same_color(ax.collections[1].get_facecolor()[0], "red")
        # ... and the caller's colours over both
        ax = genome_map.plot_genome(100, {"centromere": ([20], [30], "red")}, colours={"centromere": "blue"})
        assert matplotlib.colors.same_color(ax.collections[1].get_facecolor()[0], "blue")

    def test_group(self):
        features = {"repeats": {"short": ([10], [20], "0.7"), "long": ([50], [60], "0.3")}, "exon": ([70], [80])}
        ax = genome_map.plot_genome(100, features)
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ["repeats", "   short", "   long", "exon"]
        assert matplotlib.colors.same_color(ax.collections[2].get_facecolor()[0], "0.3")

    def test_reversed_intervals_show_their_direction(self):
        # A kind with a reversed interval is drawn with chevrons along each interval: here 6
        # (one every 100 / 60 positions) along each of two intervals of 10 positions
        ax = genome_map.plot_genome(100, {"region": ([10, 50], [20, 40])})
        assert [len(line.get_xdata()) for line in ax.lines] == [6, 6]
        # Thin forwards, bold reversed
        forwards, backwards = ax.lines
        assert forwards.get_markeredgewidth() < backwards.get_markeredgewidth()
        # Without a reversed interval, no chevrons
        assert len(genome_map.plot_genome(100, {"region": ([10], [20])}).lines) == 0

    def test_only_chevrons(self):
        # A kind of colour "none" is drawn only as chevrons (over other features), and shown
        # as a chevron in the legend
        features = {"exon": ([0], [100]), "region": ([20], [10])}
        ax = genome_map.plot_genome(100, features, colours={"region": "none"})
        assert len(ax.lines) == 1
        (exon, region) = ax.get_legend().legend_handles
        assert region.get_marker() is not None
        assert region.get_linestyle() == "None"

    def test_outline(self):
        # The kinds of a group outlined in black, in the plot and the legend
        features = genome_map.features(loci_with_centromere(), 0)
        ax = genome_map.plot_genome(1000, features, outline={"microsatellite"})
        microsatellites, centromere = ax.collections[1:3], ax.collections[3]
        for collection in microsatellites:
            assert matplotlib.colors.same_color(collection.get_edgecolor()[0], "black")
        assert not matplotlib.colors.same_color(centromere.get_edgecolor()[0], "black")
        handles = ax.get_legend().legend_handles
        assert matplotlib.colors.same_color(handles[1].get_edgecolor(), "black")

    def test_marks(self):
        # Marks extend above and below the bar
        ax = genome_map.plot_genome(100, {"indel": ([40], [41]), "exon": ([10], [20])}, marks={"indel"})
        bar, indel, exon = ax.collections
        assert indel.get_paths()[0].vertices[:, 1].min() < bar.get_paths()[0].vertices[:, 1].min()
        assert indel.get_paths()[0].vertices[:, 1].max() > bar.get_paths()[0].vertices[:, 1].max()
        assert exon.get_paths()[0].vertices[:, 1].max() == bar.get_paths()[0].vertices[:, 1].max()
        # Black, unless given a colour, and shown in the legend as a mark across a piece of bar
        assert matplotlib.colors.same_color(indel.get_facecolor()[0], "black")
        assert isinstance(ax.get_legend().legend_handles[0], matplotlib.patches.Rectangle)

    def test_without_xaxis(self):
        ax = genome_map.plot_genome(100, {}, xaxis=False)
        assert not ax.spines["bottom"].get_visible()
        assert ax.get_xlabel() == ""
        assert genome_map.plot_genome(100, {}).spines["bottom"].get_visible()

    def test_reversed_centromere(self):
        # A centromere given backwards narrows the bar in the same way
        ax = genome_map.plot_genome(1000, {"centromere": ([300], [200])})
        bar = ax.collections[0]
        assert [(p.vertices[:, 0].min(), p.vertices[:, 0].max()) for p in bar.get_paths()] == [(0, 200), (300, 1000)]

    def test_chevrons_bounded(self):
        # A long reversed feature, zoomed in on, has at most MAX_CHEVRONS chevrons
        ax = genome_map.plot_genome(10**8, {"region": ([10**8], [0])}, left=0, right=100)
        (chevrons,) = ax.lines
        assert len(chevrons.get_xdata()) == genome_map.MAX_CHEVRONS

    def test_xaxis_restored(self):
        # Axes reused with xaxis=True after xaxis=False show the axis again
        ax = genome_map.plot_genome(100, {}, xaxis=False)
        genome_map.plot_genome(100, {}, ax=ax, xaxis=True)
        assert ax.spines["bottom"].get_visible()

    def test_bar_narrows_at_the_centromere(self):
        ax = genome_map.plot_genome(1000, {"centromere": ([200], [300])})
        bar = ax.collections[0]
        assert [(p.vertices[:, 0].min(), p.vertices[:, 0].max()) for p in bar.get_paths()] == [(0, 200), (300, 1000)]

    def test_centromere_narrower_in_the_legend(self):
        ax = genome_map.plot_genome(1000, genome_map.features(loci_with_centromere(), 0))
        centromere = ax.get_legend().legend_handles[-1]
        assert centromere.get_linewidth() == 4  # (a line, narrower than the boxes)

    def test_zoomed(self):
        ax = genome_map.plot_genome(1000, genome_map.features(loci_with_centromere(), 0), left=150, right=350)
        assert ax.get_xlim() == (150, 350)
        # Every feature is drawn, not only those shown, so the plot can be panned
        assert [len(c.get_paths()) for c in ax.collections] == [2, 1, 1, 1]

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
            (100, {"exon": (np.array([10]), np.array([10]))}, {}, "must have a length"),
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


class TestHomologousIntervals:
    def test_forward_and_reversed(self):
        # Genome 1 has positions 10 to 20 of the root reversed; genome 2 doesn't
        gig = graph((1, 0, 10, 0, 10), (1, 10, 20, 20, 10), (1, 20, 30, 20, 30), (2, 0, 30, 0, 30))
        starts, ends = genome_map.homologous_intervals(gig, 2, 0, 12, 18)
        assert (starts.tolist(), ends.tolist()) == ([12], [18])
        starts, ends = genome_map.homologous_intervals(gig, 1, 0, 12, 18)
        assert (starts.tolist(), ends.tolist()) == ([18], [12])  # (reversed: from 18 back to 12)

    def test_with_itself(self):
        gig = graph((1, 0, 20, 0, 20))
        starts, ends = genome_map.homologous_intervals(gig, 1, 1, 5, 25)
        assert (starts.tolist(), ends.tolist()) == ([5], [20])  # (clipped to the genome)

    def test_across_an_indel(self):
        # Genome 1 has 5 new positions, 10 to 15: the root's 5 to 20 are two intervals of it
        gig = graph((1, 0, 10, 0, 10), (1, 15, 25, 10, 20))
        starts, ends = genome_map.homologous_intervals(gig, 1, 0, 5, 20)
        assert (starts.tolist(), ends.tolist()) == ([5, 15], [10, 25])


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

    def test_each_chromosome(self):
        # Genome 3 inherits chromosome 0 from founder 1, and chromosome 1 from founder 2
        tables = gigl.Tables()
        for t in (2, 1, 1, 0):
            tables.nodes.add_row(t)
        for founder in (1, 2):
            for chromosome in (0, 1):
                tables.iedges.add_row(
                    founder, 0, child_right=20, child_chromosome=chromosome, parent_chromosome=chromosome
                )
        tables.iedges.add_row(3, 1, child_right=20, child_chromosome=0, parent_chromosome=0)
        tables.iedges.add_row(3, 2, child_right=20, child_chromosome=1, parent_chromosome=1)
        tables.sort()
        gig = tables.graph()
        assert as_lists(genome_map.painted(gig, 3, [1, 2])) == {1: [(0, 20)]}
        assert as_lists(genome_map.painted(gig, 3, [1, 2], chromosome=1)) == {2: [(0, 20)]}

    def test_new_material_not_painted(self):
        gig = graph((1, 0, 10, 0, 10), (1, 15, 25, 10, 20))
        assert as_lists(genome_map.painted(gig, 1, [0])) == {0: [(0, 10), (15, 25)]}

    def test_drawn_with_founder_ids_in_the_legend(self):
        gig = graph((1, 0, 20, 0, 20))
        ax = genome_map.plot_genome(20, genome_map.painted(gig, 1, [0]))
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ["0"]


class TestFounderColours:
    def test_no_greys(self):
        colours = genome_map.founder_colours(range(9))
        assert len(set(colours.values())) == 9
        for colour in colours.values():
            r, g, b = colour
            assert not (r == g == b)

    def test_repeats_after_9(self):
        colours = genome_map.founder_colours(range(10))
        assert colours[9] == colours[0]


class TestPlotGenomes:
    @staticmethod
    def bands(ax):
        # The bands between genomes (the first two collections): of homology, and the parts
        # of them that join features of the same kind
        return [len(c.get_paths()) for c in ax.collections[:2]]

    @staticmethod
    def inversion():
        # Genome 1 has positions 10 to 20 of the root reversed; genome 2 doesn't
        return graph((1, 0, 10, 0, 10), (1, 10, 20, 20, 10), (1, 20, 30, 20, 30), (2, 0, 30, 0, 30))

    def test_inversion(self):
        ax = genome_map.plot_genomes(self.inversion(), [1, 2])
        assert self.bands(ax) == [3, 0]
        assert [t.get_text() for t in ax.get_yticklabels()] == ["genome 1", "genome 2"]
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ["homology"]

    def test_bands_joining_features(self):
        # The region homologous to the root's 10 to 20 in each genome: the band joining them is
        # in the region's colour (and crosses over, as it is reversed in genome 1)
        gig = self.inversion()
        features = {u: {"region": genome_map.homologous_intervals(gig, u, 0, 10, 20)} for u in (1, 2)}
        ax = genome_map.plot_genomes(gig, [1, 2], features=features, colours={"region": "orange"})
        assert self.bands(ax) == [3, 1]
        (band,) = ax.collections[1].get_paths()
        top_left, top_right, bottom_right, bottom_left = band.vertices[:4]
        # (crossing over: the bottom's ends are the other way round from the top's)
        assert top_left[0] < top_right[0]
        assert bottom_right[0] < bottom_left[0]

    def test_bands_only_where_both_have_the_feature(self):
        # Genome 1 has the feature at 5 to 20, genome 2 at 10 to 15: only 10 to 15 is coloured
        gig = graph((1, 0, 30, 0, 30), (2, 0, 30, 0, 30))
        features = {1: {"region": ([5], [20])}, 2: {"region": ([10], [15])}}
        ax = genome_map.plot_genomes(gig, [1, 2], features=features)
        (band,) = ax.collections[1].get_paths()
        assert (band.vertices[:4, 0].min(), band.vertices[:4, 0].max()) == (10, 15)

    def test_same_arrangement(self):
        gig = graph((1, 0, 30, 0, 30), (2, 0, 30, 0, 30))
        features = {u: {"region": ([10], [20])} for u in (1, 2)}
        ax = genome_map.plot_genomes(gig, [1, 2], features=features)
        assert self.bands(ax) == [1, 1]
        (band,) = ax.collections[1].get_paths()
        top_left, top_right, bottom_right, bottom_left = band.vertices[:4]
        # (not crossing: the bottom's ends are the same way round as the top's)
        assert top_left[0] < top_right[0]
        assert bottom_left[0] < bottom_right[0]

    def test_no_band_for_an_insertion(self):
        # Genome 1 has 5 new positions, 10 to 15, so has two bands to genome 2, not one
        gig = graph((1, 0, 10, 0, 10), (1, 15, 25, 10, 20), (2, 0, 20, 0, 20))
        ax = genome_map.plot_genomes(gig, [1, 2])
        assert self.bands(ax) == [2, 0]

    def test_features(self):
        gig = graph((1, 0, 30, 0, 30), (2, 0, 30, 0, 30))
        ax = genome_map.plot_genomes(gig, [1, 2], features={1: {"exon": ([5], [8])}})
        assert "exon" in [t.get_text() for t in ax.get_legend().get_texts()]

    def test_no_genomes(self):
        with pytest.raises(ValueError, match="at least one genome"):
            genome_map.plot_genomes(graph((1, 0, 30, 0, 30)), [])
