import matplotlib
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
import pytest

import giglib as gigl
from giglib.tools import features, viz
from giglib.tools.simulation.microsatellites_forward import Loci
from tests.tools.test_homology import cnv_tables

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


class TestLociFeatures:
    def test_with_centromere(self):
        features = viz.loci_features(loci_with_centromere(), 1)
        microsatellites = features["microsatellite"]
        assert list(microsatellites) == ["2 bp repeat", "3 bp repeat"]
        starts, ends, shade = microsatellites["2 bp repeat"]
        assert (starts.tolist(), ends.tolist(), shade) == ([100], [112], viz.unit_shade(2))
        starts, ends, shade = microsatellites["3 bp repeat"]
        assert (starts.tolist(), ends.tolist(), shade) == ([520], [532], viz.unit_shade(3))
        assert features["centromere"][0].tolist() == [210]
        assert features["centromere"][1].tolist() == [320]

    def test_longer_units_darker(self):
        assert float(viz.unit_shade(3)) < float(viz.unit_shade(2))
        assert viz.unit_shade(6) == viz.unit_shade(10)

    def test_without_centromere(self):
        loci = Loci([2, 2], {0: ([100, 500], [5, 4])})
        features = viz.loci_features(loci, 0)
        assert list(features) == ["microsatellite"]
        assert features["microsatellite"]["2 bp repeat"][1].tolist() == [110, 508]

    def test_one_chromosome(self):
        loci = Loci([2, 3, 2], {0: ([100, 520, 40], [6, 4, 5])}, chromosomes=[0, 0, 1])
        assert viz.loci_features(loci, 0)["microsatellite"]["2 bp repeat"][0].tolist() == [100]
        assert viz.loci_features(loci, 0, chromosome=1)["microsatellite"]["2 bp repeat"][0].tolist() == [40]


class TestPlotGenome:
    def test_draws_each_kind(self):
        ax = viz.plot_genome(1000, viz.loci_features(loci_with_centromere(), 0))
        # The bar (in two pieces, either side of the centromere), then one collection for
        # each kind of feature: the microsatellites with each length of unit, then the
        # centromere
        assert [len(c.get_paths()) for c in ax.collections] == [2, 1, 1, 1]
        # The microsatellites are a group, with their kinds listed under it
        legend = [t.get_text() for t in ax.get_legend().get_texts()]
        assert legend == ["microsatellite", "   2 bp repeat", "   3 bp repeat", "centromere"]
        assert ax.get_xlim() == (0, 1000)

    def test_white_bar(self):
        ax = viz.plot_genome(100, {})
        assert matplotlib.colors.same_color(ax.collections[0].get_facecolor()[0], "white")

    def test_own_colour(self):
        ax = viz.plot_genome(100, {"repeat": ([10, 50], [20, 60], "red")})
        assert matplotlib.colors.same_color(ax.collections[1].get_facecolor()[0], "red")
        # Overridden by colours
        ax = viz.plot_genome(100, {"repeat": ([10, 50], [20, 60], "red")}, colours={"repeat": "blue"})
        assert matplotlib.colors.same_color(ax.collections[1].get_facecolor()[0], "blue")

    def test_own_colour_of_a_built_in_kind(self):
        # A feature's own colour takes precedence over the default for its kind (COLOURS)
        ax = viz.plot_genome(100, {"centromere": ([20], [30], "red")})
        assert matplotlib.colors.same_color(ax.collections[1].get_facecolor()[0], "red")
        # ... and the caller's colours over both
        ax = viz.plot_genome(100, {"centromere": ([20], [30], "red")}, colours={"centromere": "blue"})
        assert matplotlib.colors.same_color(ax.collections[1].get_facecolor()[0], "blue")

    def test_group(self):
        features = {"repeats": {"short": ([10], [20], "0.7"), "long": ([50], [60], "0.3")}, "exon": ([70], [80])}
        ax = viz.plot_genome(100, features)
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ["repeats", "   short", "   long", "exon"]
        assert matplotlib.colors.same_color(ax.collections[2].get_facecolor()[0], "0.3")

    def test_reversed_intervals_show_their_direction(self):
        # A kind with a reversed interval is drawn with chevrons along each interval: here 6
        # (one every 100 / 60 positions) along each of two intervals of 10 positions
        ax = viz.plot_genome(100, {"region": ([10, 50], [20, 40])})
        assert [len(line.get_xdata()) for line in ax.lines] == [6, 6]
        # Thin forwards, bold reversed
        forwards, backwards = ax.lines
        assert forwards.get_markeredgewidth() < backwards.get_markeredgewidth()
        # Without a reversed interval, no chevrons
        assert len(viz.plot_genome(100, {"region": ([10], [20])}).lines) == 0

    def test_only_chevrons(self):
        # A kind of colour "none" is drawn only as chevrons (over other features), and shown
        # as a chevron in the legend
        features = {"exon": ([0], [100]), "region": ([20], [10])}
        ax = viz.plot_genome(100, features, colours={"region": "none"})
        assert len(ax.lines) == 1
        (exon, region) = ax.get_legend().legend_handles
        assert region.get_linestyle() == "None"
        # (reversed, as all its intervals are: pointing left, and bold)
        assert region.get_marker().vertices[1][0] < 0
        assert region.get_markeredgewidth() == 2

    def test_arrows(self):
        # Each interval of a kind drawn as arrows is a block with a pointed end, pointing from
        # its start to its end, with no chevrons
        ax = viz.plot_genome(100, {"gene": ([10, 60], [30, 50])}, arrows=["gene"])
        (arrows,) = (c for c in ax.collections if c.get_gid() == "arrows")
        forwards, backwards = (path.vertices for path in arrows.get_paths())
        assert max(forwards[:, 0]) == 30  # the point, at the end
        assert forwards[2, 0] == 30
        assert backwards[2, 0] == 50  # pointing left, to its end
        assert min(backwards[:, 0]) == 50
        assert len(ax.lines) == 0
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ["gene"]

    def test_arrows_of_a_group(self):
        features = {"genes": {"AMY1": ([10], [30]), "AMY2A": ([50], [40])}}
        ax = viz.plot_genome(100, features, arrows=["genes"])
        polygons = [c for c in ax.collections if c.get_gid() == "arrows"]
        assert len(polygons) == 2

    def test_arrows_that_are_marks(self):
        # A mark drawn as arrows extends above and below the bar, as other marks do
        plain = viz.plot_genome(100, {"gene": ([10], [30])}, arrows=["gene"])
        marked = viz.plot_genome(100, {"gene": ([10], [30])}, arrows=["gene"], marks=["gene"])
        heights = [
            np.ptp(next(c for c in ax.collections if c.get_gid() == "arrows").get_paths()[0].vertices[:, 1])
            for ax in (plain, marked)
        ]
        assert heights[1] > heights[0]

    def test_arrows_cut_at_the_centromere(self):
        # A gene across the centromere is cut there, as bands are, with the point only on the
        # piece that holds its end
        features = {"centromere": ([45], [55]), "gene": ([70], [30])}
        ax = viz.plot_genome(100, features, arrows=["gene"])
        (arrows,) = (c for c in ax.collections if c.get_gid() == "arrows")
        pieces = sorted(
            (min(p.vertices[:, 0]), max(p.vertices[:, 0]), len(set(p.vertices[:, 0]))) for p in arrows.get_paths()
        )
        assert [(left, right) for left, right, _ in pieces] == [(30, 45), (55, 70)]
        assert [corners for _, _, corners in pieces] == [3, 2]  # pointed (to 30), then a plain block

    def test_arrows_ending_in_the_centromere(self):
        # An arrow whose end is in the centromere is still pointed, at the centromere's edge
        features = {"centromere": ([45], [55]), "gene": ([10], [50])}
        ax = viz.plot_genome(100, features, arrows=["gene"])
        (arrows,) = (c for c in ax.collections if c.get_gid() == "arrows")
        (path,) = arrows.get_paths()
        assert (min(path.vertices[:, 0]), max(path.vertices[:, 0])) == (10, 45)
        assert len(set(path.vertices[:, 0])) == 3  # pointed

    def test_arrows_with_no_colour(self):
        # An arrow with no colour couldn't be seen, so it is still drawn as chevrons
        ax = viz.plot_genome(100, {"region": ([30], [10])}, colours={"region": "none"}, arrows=["region"])
        assert not any(c.get_gid() == "arrows" for c in ax.collections)
        assert len(ax.lines) == 1

    def test_outline(self):
        # The kinds of a group outlined in black, in the plot and the legend
        features = viz.loci_features(loci_with_centromere(), 0)
        ax = viz.plot_genome(1000, features, outline={"microsatellite"})
        microsatellites, centromere = ax.collections[1:3], ax.collections[3]
        for collection in microsatellites:
            assert matplotlib.colors.same_color(collection.get_edgecolor()[0], "black")
        assert not matplotlib.colors.same_color(centromere.get_edgecolor()[0], "black")
        handles = ax.get_legend().legend_handles
        assert matplotlib.colors.same_color(handles[1].get_edgecolor(), "black")

    def test_marks(self):
        # Marks extend above and below the bar
        ax = viz.plot_genome(100, {"indel": ([40], [41]), "exon": ([10], [20])}, marks={"indel"})
        bar, indel, exon = ax.collections
        assert indel.get_paths()[0].vertices[:, 1].min() < bar.get_paths()[0].vertices[:, 1].min()
        assert indel.get_paths()[0].vertices[:, 1].max() > bar.get_paths()[0].vertices[:, 1].max()
        assert exon.get_paths()[0].vertices[:, 1].max() == bar.get_paths()[0].vertices[:, 1].max()
        # Black, unless given a colour, and shown in the legend as a mark across a piece of bar
        assert matplotlib.colors.same_color(indel.get_facecolor()[0], "black")
        assert isinstance(ax.get_legend().legend_handles[0], matplotlib.patches.Rectangle)

    def test_without_xaxis(self):
        ax = viz.plot_genome(100, {}, xaxis=False)
        assert not ax.spines["bottom"].get_visible()
        assert ax.get_xlabel() == ""
        assert viz.plot_genome(100, {}).spines["bottom"].get_visible()

    def test_reversed_centromere(self):
        # A centromere given backwards narrows the bar in the same way
        ax = viz.plot_genome(1000, {"centromere": ([300], [200])})
        bar = ax.collections[0]
        assert [(p.vertices[:, 0].min(), p.vertices[:, 0].max()) for p in bar.get_paths()] == [(0, 200), (300, 1000)]

    def test_chevrons_bounded(self):
        # A long reversed feature, zoomed in on, has at most MAX_CHEVRONS chevrons
        ax = viz.plot_genome(10**8, {"region": ([10**8], [0])}, left=0, right=100)
        (chevrons,) = ax.lines
        assert len(chevrons.get_xdata()) == viz.MAX_CHEVRONS

    def test_xaxis_restored(self):
        # Axes reused with xaxis=True after xaxis=False show the axis again
        ax = viz.plot_genome(100, {}, xaxis=False)
        viz.plot_genome(100, {}, ax=ax, xaxis=True)
        assert ax.spines["bottom"].get_visible()

    def test_bar_narrows_at_the_centromere(self):
        ax = viz.plot_genome(1000, {"centromere": ([200], [300])})
        bar = ax.collections[0]
        assert [(p.vertices[:, 0].min(), p.vertices[:, 0].max()) for p in bar.get_paths()] == [(0, 200), (300, 1000)]

    def test_centromere_narrower_in_the_legend(self):
        ax = viz.plot_genome(1000, viz.loci_features(loci_with_centromere(), 0))
        centromere = ax.get_legend().legend_handles[-1]
        assert centromere.get_linewidth() == 4  # (a line, narrower than the boxes)

    def test_filled_features_cut_at_the_centromere(self):
        # A painting (or any feature filling the bar) isn't drawn over the centromere, so the
        # genome narrows there; marks are drawn over it
        features = {"founder": ([0], [1000]), "centromere": ([200], [300]), "indel": ([250], [251])}
        ax = viz.plot_genome(1000, features, marks={"indel"})
        founder = ax.collections[1]
        assert [(p.vertices[:, 0].min(), p.vertices[:, 0].max()) for p in founder.get_paths()] == [
            (0, 200),
            (300, 1000),
        ]
        assert len(ax.collections[3].get_paths()) == 1

    def test_touching_features_drawn_separately(self):
        # e.g. tandem copies, so that an outline shows that they are two
        ax = viz.plot_genome(100, {"copy": ([10, 30], [30, 50])}, outline={"copy"})
        assert len(ax.collections[1].get_paths()) == 2

    def test_zoomed(self):
        ax = viz.plot_genome(1000, viz.loci_features(loci_with_centromere(), 0), left=150, right=350)
        assert ax.get_xlim() == (150, 350)
        # Every feature is drawn, not only those shown, so the plot can be panned
        assert [len(c.get_paths()) for c in ax.collections] == [2, 1, 1, 1]

    def test_other_kinds_and_colours(self):
        features = {"exon": ([10, 50], [20, 60]), "centromere": ([30], [40])}
        ax = viz.plot_genome(100, features, colours={"exon": "red"})
        exon, centromere = ax.collections[1:]
        assert matplotlib.colors.same_color(exon.get_facecolor()[0], "red")
        assert matplotlib.colors.same_color(centromere.get_facecolor()[0], viz.COLOURS["centromere"])

    def test_more_kinds_than_colours(self):
        # The colour cycle repeats, rather than running out
        num_colours = len(plt.rcParams["axes.prop_cycle"].by_key()["color"])
        features = {f"kind {i}": ([i], [i + 1]) for i in range(num_colours + 2)}
        ax = viz.plot_genome(100, features)
        assert len(ax.collections) == 1 + num_colours + 2

    def test_without_legend(self):
        ax = viz.plot_genome(1000, viz.loci_features(loci_with_centromere(), 0), legend=False)
        assert ax.get_legend() is None

    def test_no_features(self):
        ax = viz.plot_genome(100, {})
        assert len(ax.collections) == 1
        assert ax.get_legend() is None

    def test_given_axes(self):
        _, ax = plt.subplots()
        assert viz.plot_genome(100, {}, ax=ax) is ax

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
            viz.plot_genome(length, features, **kwargs)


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


class TestFounderColours:
    def test_no_greys(self):
        colours = viz.founder_colours(range(9))
        assert len(set(colours.values())) == 9
        for colour in colours.values():
            r, g, b = colour
            assert not (r == g == b)

    def test_repeats_after_9(self):
        colours = viz.founder_colours(range(10))
        assert colours[9] == colours[0]


class TestDirectionHandles:
    def test_thin_forwards_bold_reversed(self):
        forwards, backwards = viz.direction_handles("normal", "inverted")
        assert (forwards.get_label(), backwards.get_label()) == ("normal", "inverted")
        assert forwards.get_markeredgewidth() < backwards.get_markeredgewidth()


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
        ax = viz.plot_genomes(self.inversion(), [1, 2])
        assert self.bands(ax) == [3, 0]
        assert [t.get_text() for t in ax.get_yticklabels()] == ["genome 1", "genome 2"]
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ["direction", "homology"]

    def test_directions(self):
        # Chevrons along each genome's material, relative to the root: genome 1's reversed
        # interval is bold, and the bands are unchanged
        ax = viz.plot_genomes(self.inversion(), [1, 2], directions=True)
        assert self.bands(ax) == [3, 0]
        widths = sorted(line.get_markeredgewidth() for line in ax.lines)
        assert len(widths) == 4  # genome 1's three intervals and genome 2's one
        assert widths[-1] > widths[0]
        assert widths.count(widths[-1]) == 1
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ["direction", "homology"]
        assert len(viz.plot_genomes(self.inversion(), [1, 2], directions=False).lines) == 0

    def test_directions_everywhere_with_nothing_reversed(self):
        gig = graph((1, 0, 30, 0, 30), (2, 0, 30, 0, 30))
        ax = viz.plot_genomes(gig, [1, 2], directions=True)
        assert len(ax.lines) == 2  # forwards chevrons along each genome

    def test_directions_use_the_mode(self):
        # The root's genome is copied twice into A, the second copy inverted; u inherits both
        # copies, v only the first. The first MRCA of u and v is A, with no reversal, but u's
        # second copy is closest (through the root) to v's, reversed
        tables = gigl.Tables()
        root = tables.nodes.add_row(2)
        a = tables.nodes.add_row(1)
        u = tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
        v = tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
        tables.iedges.add_row(a, root, child_left=0, child_right=10, parent_left=0, parent_right=10)
        tables.iedges.add_row(a, root, child_left=10, child_right=20, parent_left=10, parent_right=0)
        tables.iedges.add_row(u, a, child_left=0, child_right=20, parent_left=0, parent_right=20)
        tables.iedges.add_row(v, a, child_left=0, child_right=10, parent_left=0, parent_right=10)
        tables.sort()
        gig = tables.graph()
        assert len(viz.plot_genomes(gig, [u, v]).lines) == 0
        ax = viz.plot_genomes(gig, [u, v], mode="closest_homologues")
        widths = [line.get_markeredgewidth() for line in ax.lines]
        assert max(widths) > min(widths)  # bold where reversed

    def test_directions_clash_with_a_feature(self):
        regions = {1: {"direction": ([0], [5])}}
        with pytest.raises(ValueError, match="named 'direction'"):
            viz.plot_genomes(self.inversion(), [1, 2], features=regions)

    def test_directions_clash_with_a_grouped_feature(self):
        regions = {1: {"annotations": {"direction": ([0], [5], "red")}}}
        with pytest.raises(ValueError, match="named 'direction'"):
            viz.plot_genomes(self.inversion(), [1, 2], features=regions)

    def test_directions_clash_with_a_group(self):
        regions = {1: {"direction": {"exon": ([2], [6], "red")}}}
        with pytest.raises(ValueError, match="named 'direction'"):
            viz.plot_genomes(self.inversion(), [1, 2], features=regions)

    def test_directions_with_a_genome_drawn_twice(self):
        ax = viz.plot_genomes(self.inversion(), [1, 1], directions=True)
        assert len(ax.lines) == 2  # chevrons along both rows

    def test_directions_with_an_empty_reference(self):
        # Genome 3 has no material: there is nothing to show directions along
        tables = self.inversion().tables.copy()
        empty = tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
        ax = viz.plot_genomes(tables.graph(), [empty, 2], directions=True)
        assert len(ax.lines) == 0

    def test_bad_directions(self):
        with pytest.raises(ValueError, match="None, True or False"):
            viz.plot_genomes(self.inversion(), [1, 2], directions=0)

    def test_directions_only_where_reversed(self):
        # By default, only the material homologous to the part of genome 1 (the first, so the
        # reference) that is reversed in genome 2, its 10 to 20, has chevrons: thin in genome 1,
        # bold in genome 2
        ax = viz.plot_genomes(self.inversion(), [1, 2])
        forwards, backwards = sorted(ax.lines, key=lambda line: line.get_markeredgewidth())
        assert forwards.get_markeredgewidth() < backwards.get_markeredgewidth()
        assert min(forwards.get_xdata()) >= 10
        assert max(forwards.get_xdata()) <= 20
        # With nothing reversed, no chevrons
        gig = graph((1, 0, 30, 0, 30), (2, 0, 30, 0, 30))
        assert len(viz.plot_genomes(gig, [1, 2]).lines) == 0

    def test_arrows(self):
        gig = self.inversion()
        regions = {u: {"region": features.homologous_intervals(gig, u, 0, 10, 20)} for u in (1, 2)}
        ax = viz.plot_genomes(gig, [1, 2], features=regions, arrows=["region"])
        polygons = [c for c in ax.collections if c.get_gid() == "arrows"]
        assert len(polygons) == 2  # one for each genome

    def test_arrows_given_as_an_iterator(self):
        # Every genome gets the arrows, not just the first
        gig = self.inversion()
        regions = {u: {"region": features.homologous_intervals(gig, u, 0, 10, 20)} for u in (1, 2)}
        ax = viz.plot_genomes(gig, [1, 2], features=regions, arrows=iter(["region"]))
        assert len([c for c in ax.collections if c.get_gid() == "arrows"]) == 2

    def test_bands_joining_features(self):
        # The region homologous to the root's 10 to 20 in each genome: the band joining them is
        # in the region's colour (and crosses over, as it is reversed in genome 1)
        gig = self.inversion()
        regions = {u: {"region": features.homologous_intervals(gig, u, 0, 10, 20)} for u in (1, 2)}
        ax = viz.plot_genomes(gig, [1, 2], features=regions, colours={"region": "orange"})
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
        ax = viz.plot_genomes(gig, [1, 2], features=features)
        (band,) = ax.collections[1].get_paths()
        assert (band.vertices[:4, 0].min(), band.vertices[:4, 0].max()) == (10, 15)

    def test_bands_for_a_kind_in_two_groups(self):
        # "region" is in two groups of genome 1, and both its intervals are joined to genome 2
        gig = graph((1, 0, 70, 0, 70), (2, 0, 70, 0, 70))
        features = {
            1: {"A": {"region": ([10], [20])}, "B": {"region": ([50], [60])}},
            2: {"region": ([10], [60])},
        }
        ax = viz.plot_genomes(gig, [1, 2], features=features)
        lefts = sorted(band.vertices[0, 0] for band in ax.collections[1].get_paths())
        assert lefts == [10, 50]

    def test_same_arrangement(self):
        gig = graph((1, 0, 30, 0, 30), (2, 0, 30, 0, 30))
        features = {u: {"region": ([10], [20])} for u in (1, 2)}
        ax = viz.plot_genomes(gig, [1, 2], features=features)
        assert self.bands(ax) == [1, 1]
        (band,) = ax.collections[1].get_paths()
        top_left, top_right, bottom_right, bottom_left = band.vertices[:4]
        # (not crossing: the bottom's ends are the same way round as the top's)
        assert top_left[0] < top_right[0]
        assert bottom_left[0] < bottom_right[0]

    def test_no_band_for_an_insertion(self):
        # Genome 1 has 5 new positions, 10 to 15, so has two bands to genome 2, not one
        gig = graph((1, 0, 10, 0, 10), (1, 15, 25, 10, 20), (2, 0, 20, 0, 20))
        ax = viz.plot_genomes(gig, [1, 2])
        assert self.bands(ax) == [2, 0]

    def test_features(self):
        gig = graph((1, 0, 30, 0, 30), (2, 0, 30, 0, 30))
        ax = viz.plot_genomes(gig, [1, 2], features={1: {"exon": ([5], [8])}})
        assert "exon" in [t.get_text() for t in ax.get_legend().get_texts()]

    def test_no_genomes(self):
        with pytest.raises(ValueError, match="at least one genome"):
            viz.plot_genomes(graph((1, 0, 30, 0, 30)), [])

    def test_translucent_bands(self):
        # So that overlapping bands (e.g. from two copies of a region) show darker
        ax = viz.plot_genomes(self.inversion(), [1, 2])
        assert ax.collections[0].get_alpha() < 1

    def test_left_aligned(self):
        # Genome 1 is 20 long and genome 2 is 10 (the root's positions 10 to 20)
        gig = graph((1, 0, 20, 0, 20), (2, 0, 10, 10, 20))
        ax = viz.plot_genomes(gig, [1, 2])
        (band,) = ax.collections[0].get_paths()
        assert band.vertices[:4, 0].tolist() == [10, 20, 10, 0]
        assert ax.xaxis.get_visible()
        assert ax.get_xlabel() == "position"

    @pytest.mark.parametrize(("align", "shift"), [("centre", 5), ("right", 10)])
    def test_aligned(self, align, shift):
        # The shorter genome 2 is moved along, and its band with it
        gig = graph((1, 0, 20, 0, 20), (2, 0, 10, 10, 20))
        ax = viz.plot_genomes(gig, [1, 2], align=align)
        (band,) = ax.collections[0].get_paths()
        assert band.vertices[:4, 0].tolist() == [10, 20, 10 + shift, shift]
        # Positions are labelled on each genome, rather than on a shared axis
        assert ax.get_xlabel() == ""
        assert [t.get_text() for t in ax.texts] == ["0 b", "20 b", "0 b", "10 b"]

    def test_bad_align(self):
        with pytest.raises(ValueError, match="align must be one of"):
            viz.plot_genomes(graph((1, 0, 30, 0, 30), (2, 0, 30, 0, 30)), [1, 2], align="center")


def pedigree():
    """
    A parent (node 0, 30 long) with two children: node 1 inherits it all, with positions 10 to
    20 inverted, and node 2 inherits positions 0 to 10 twice (a tandem duplication, so is 20 long)
    """
    return graph(
        (1, 0, 10, 0, 10),
        (1, 10, 20, 20, 10),
        (1, 20, 30, 20, 30),
        (2, 0, 10, 0, 10),
        (2, 10, 20, 0, 10),
    )


class TestInheritanceLayout:
    def test_rows(self):
        # The children are side by side, 3 apart (a tenth of the longest), and the parent is
        # centred above them
        layout = viz.inheritance_layout(pedigree(), [[0], [1, 2]])
        assert layout == {0: (11.5, 1.35), 1: (0, 0.35), 2: (33, 0.35)}

    def test_no_genomes(self):
        with pytest.raises(ValueError, match="at least one genome"):
            viz.inheritance_layout(pedigree(), [[]])

    def test_genome_drawn_twice(self):
        with pytest.raises(ValueError, match="only be drawn once"):
            viz.inheritance_layout(pedigree(), [[0], [1, 0]])

    @pytest.mark.parametrize(("align", "x"), [("left", 0), ("right", 23)])
    def test_aligned(self, align, x):
        # The parent (30 long) is above the left or right end of the row below (53 wide)
        layout = viz.inheritance_layout(pedigree(), [[0], [1, 2]], align=align)
        assert layout[0] == (x, 1.35)

    def test_bad_align(self):
        with pytest.raises(ValueError, match="align must be one of"):
            viz.inheritance_layout(pedigree(), [[0], [1]], align="center")


class TestPlotInheritance:
    def test_a_band_for_each_iedge(self):
        ax = viz.plot_inheritance(pedigree(), [[0], [1, 2]])
        assert len(ax.collections[0].get_paths()) == 5
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ["direction", "inherited"]

    def test_inversion_crosses_over(self):
        # The band of node 1's inverted iedge, from the bottom of the parent's bar (placed at
        # 11.5) to the top of the child's (at 0)
        ax = viz.plot_inheritance(pedigree(), [[0], [1, 2]])
        band = ax.collections[0].get_paths()[1]
        top_left, top_right, bottom_right, bottom_left = band.vertices[:4]
        assert (top_left[0], top_right[0]) == (11.5 + 20, 11.5 + 10)
        assert (bottom_right[0], bottom_left[0]) == (20, 10)

    def test_only_iedges_between_genomes_drawn(self):
        ax = viz.plot_inheritance(pedigree(), [[0], [1]])
        assert len(ax.collections[0].get_paths()) == 3

    def test_labels(self):
        ax = viz.plot_inheritance(pedigree(), [[0], [1, 2]], labels={0: "P"})
        texts = [t.get_text() for t in ax.texts]
        assert "P" in texts
        assert "1" in texts  # (by default, its node ID)
        assert "30 b" in texts  # (the end of the parent)

    def test_features(self):
        ax = viz.plot_inheritance(pedigree(), [[0], [1, 2]], features={2: {"exon": ([5], [8])}})
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ["direction", "exon", "inherited"]

    @staticmethod
    def region():
        # The parent's positions 12 to 15, inverted in node 1, at its positions 15 to 18
        return {0: {"region": ([12], [15])}, 1: {"region": ([15], [18])}}

    def test_band_joining_features(self):
        ax = viz.plot_inheritance(pedigree(), [[0], [1]], features=self.region())
        (band,) = ax.collections[1].get_paths()
        top_left, top_right, bottom_right, bottom_left = band.vertices[:4]
        # (crossing over, from the parent, placed at 0, to the child, also at 0)
        assert (top_left[0], top_right[0], bottom_right[0], bottom_left[0]) == (15, 12, 18, 15)

    def test_only_feature_bands(self):
        ax = viz.plot_inheritance(pedigree(), [[0], [1]], features=self.region(), bands="features")
        assert len(ax.collections[0].get_paths()) == 0
        assert len(ax.collections[1].get_paths()) == 1
        assert "inherited" not in [t.get_text() for t in ax.get_legend().get_texts()]

    def test_no_bands(self):
        ax = viz.plot_inheritance(pedigree(), [[0], [1]], features=self.region(), bands="none")
        assert [len(c.get_paths()) for c in ax.collections[:2]] == [0, 0]

    def test_bad_bands(self):
        with pytest.raises(ValueError, match="bands must be one of"):
            viz.plot_inheritance(pedigree(), [[0], [1]], bands="some")

    def test_line_instead_of_band(self):
        # Node 1's inverted iedge (ID 1) is a line from the middle of the parent's interval,
        # at the bottom of its bar, to the middle of the child's, at the top of its bar
        ax = viz.plot_inheritance(pedigree(), [[0], [1]], lines=[1])
        assert len(ax.collections[0].get_paths()) == 2
        (line,) = ax.collections[2].get_segments()
        assert np.allclose(line, [[15, 1.35], [15, 0.65]])
        assert ax.collections[2].get_linestyle()[0][1] is not None  # (dotted, not solid)

    def test_line_in_feature_colour(self):
        # A line is in a feature's colour if it joins the feature all along, and grey otherwise
        features = {0: {"region": ([0], [10])}, 2: {"region": ([0], [10])}}
        ax = viz.plot_inheritance(pedigree(), [[0], [2]], features=features, colours={"region": "red"}, lines=[3, 4])
        first, second = ax.collections[2].get_colors()
        assert matplotlib.colors.to_hex(first) == "#ff0000"
        assert matplotlib.colors.to_hex(second) == matplotlib.colors.to_hex("0.2")

    def test_line_behind_bars(self):
        # A line passing a row of genomes goes behind their bars (drawn after it, at the same
        # zorder): here, node 1's iedge passes node 2's row
        ax = viz.plot_inheritance(pedigree(), [[0], [2], [1]], lines=[1])
        line_collection = ax.collections[2]
        bar_collections = ax.collections[3:]
        assert all(c.get_zorder() == line_collection.get_zorder() for c in bar_collections)

    def test_rgba_colour(self):
        # A colour given as an array, rather than a string, is not compared with "none"
        features = {u: {"region": ([0], [10])} for u in (0, 2)}
        ax = viz.plot_inheritance(pedigree(), [[0], [2]], features=features, colours={"region": np.array([1, 0, 0, 1])})
        assert len(ax.collections[1].get_paths()) == 1

    def test_no_end_labels(self):
        ax = viz.plot_inheritance(pedigree(), [[0], [1]], label_ends=False)
        assert [t.get_text() for t in ax.texts] == ["0", "1"]


class TestPlotInheritanceDirections:
    def test_directions_only_where_reversed(self):
        # Only the root's 10 to 20, and the material homologous to it, have chevrons
        gig = TestPlotGenomes.inversion()
        ax = viz.plot_inheritance(gig, [[0], [1, 2]])
        widths = sorted(line.get_markeredgewidth() for line in ax.lines)
        assert len(widths) == 3  # one interval in each genome
        assert widths[-1] > widths[0]  # bold only in genome 1
        assert widths.count(widths[-1]) == 1

    def test_directions_with_an_empty_top_row(self):
        # The reference is the first genome of the first row that has any
        gig = TestPlotGenomes.inversion()
        ax = viz.plot_inheritance(gig, [[], [0], [1, 2]])
        assert len(ax.lines) == 3
        viz.plot_inheritance(gig, [[], [0], [1, 2]], directions=False)

    def test_directions(self):
        # Genome 1 has the root's 10 to 20 reversed: the root and both genomes have chevrons,
        # bold only along genome 1's reversed interval
        gig = TestPlotGenomes.inversion()
        ax = viz.plot_inheritance(gig, [[0], [1, 2]], directions=True)
        widths = sorted(line.get_markeredgewidth() for line in ax.lines)
        assert len(widths) == 5  # the root's one interval, genome 1's three and genome 2's one
        assert widths[-1] > widths[0]
        assert widths.count(widths[-1]) == 1


class TestPlotHomology:
    @staticmethod
    def recent_and_old_tables():
        # u (node 2) has a copy of a segment from an older ancestor (node 0), and otherwise
        # inherits from a recent one (node 1), as does v (node 3)
        tables = gigl.Tables()
        tables.nodes.add_row(10)
        tables.nodes.add_row(1)
        tables.nodes.add_row(0)
        tables.nodes.add_row(0)
        tables.iedges.add_row(1, 0, child_right=20)
        tables.iedges.add_row(2, 1, child_right=20)
        tables.iedges.add_row(2, 0, child_left=20, child_right=25, parent_left=30, parent_right=35)
        tables.iedges.add_row(3, 1, child_right=20)
        tables.iedges.add_row(3, 0, child_left=20, child_right=25, parent_left=30, parent_right=35)
        tables.sort()
        tables.validate()
        return tables

    def test_segments_coloured_by_tmrca(self):
        ax = viz.plot_homology(self.recent_and_old_tables().graph(), 2, 3)
        (collection,) = ax.collections
        lines = sorted((tuple(map(tuple, seg)), t) for seg, t in zip(collection.get_segments(), collection.get_array()))
        assert lines == [(((0, 0), (20, 20)), 1), (((20, 20), (25, 25)), 10)]

    def test_matrix_coloured_by_tmrca(self):
        # As above: positions 0-20 are homologous through node 1 (time 1), and 20-25 through
        # node 0 (time 10), each with the same position of the other genome; no other pairs
        tables = self.recent_and_old_tables()
        ax = viz.plot_homology_matrix(tables.graph(), 2, 3)
        matrix = ax.images[0].get_array().filled(np.nan)
        assert matrix.shape == (25, 25)
        assert [matrix[x, x] for x in (0, 19, 20, 24)] == [1, 1, 10, 10]
        assert np.isnan(matrix).sum() == 25 * 25 - 25

    def test_matrix_genome_against_itself(self):
        # Each position's homology with itself (at the genome's time) on the diagonal, and
        # the homology between copies symmetric about it
        ax = viz.plot_homology_matrix(cnv_tables().graph(), 2, 2)
        matrix = ax.images[0].get_array().filled(np.nan)
        assert (np.diag(matrix) == 0).all()
        assert np.array_equal(matrix, matrix.T, equal_nan=True)

    @staticmethod
    def root_with_a_child():
        # A root (node 0, time 1), known to have 10 positions only from its child's iedge
        tables = gigl.Tables()
        tables.nodes.add_row(1)
        tables.nodes.add_row(0)
        tables.iedges.add_row(1, 0, child_right=10)
        tables.sort()
        tables.validate()
        return tables

    def test_diagonal_of_a_root(self):
        ax = viz.plot_homology(self.root_with_a_child().graph(), 0, 0)
        (collection,) = ax.collections
        assert [tuple(map(tuple, seg)) for seg in collection.get_segments()] == [((0, 0), (10, 10))]

    def test_diagonal_older_than_time_cutoff(self):
        # The diagonal is the homology of each position with itself, at the time of the
        # genome, so it isn't shown if that is older than the cutoff
        ax = viz.plot_homology(self.root_with_a_child().graph(), 0, 0, time_cutoff=0.5)
        (collection,) = ax.collections
        assert len(collection.get_segments()) == 0

    def test_plot_genome_against_itself(self):
        # Genome 2 has three copies of B (made in nodes 1 and 2), whose homology is
        # symmetric about the diagonal (each position's homology with itself, at time 0)
        ax = viz.plot_homology(cnv_tables().graph(), 2, 2)
        (collection,) = ax.collections
        segments = [tuple(map(tuple, s)) for s in collection.get_segments()]
        assert ((0, 0), (100, 100)) in segments
        assert {((y0, x0), (y1, x1)) for (x0, y0), (x1, y1) in segments} == set(segments)

    def test_plot_shows_old_homology(self):
        ax = viz.plot_homology(cnv_tables().graph(), 2, 3)
        (collection,) = ax.collections
        assert set(collection.get_array()) == {1, 10}

    def test_plot_closest_homologues(self):
        # Each copy's closest homologue is through the recent common ancestor (time 1), so
        # the older homology between the copies (time 10) isn't shown
        ax = viz.plot_homology(cnv_tables().graph(), 2, 3, mode="closest_homologues")
        (collection,) = ax.collections
        assert set(collection.get_array()) == {1}

    def test_axes_cover_a_root(self):
        # A root (0) has no iedges above it, but the axes cover its homology with a child
        tables = gigl.Tables()
        tables.nodes.add_row(1)
        tables.nodes.add_row(0)
        tables.iedges.add_row(1, 0, child_right=100, parent_left=100, parent_right=0)
        tables.sort()
        ax = viz.plot_homology(tables.graph(), 0, 1)
        assert ax.get_xlim() == (0, 100)
        assert ax.get_ylim() == (0, 100)
