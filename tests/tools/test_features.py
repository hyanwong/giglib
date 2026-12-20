import matplotlib
import matplotlib.pyplot as plt
import pytest

import giglib as gigl
from giglib.tools import features, viz

matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def _close_figures():
    # Some tests draw figures, which pyplot keeps open until closed
    yield
    plt.close("all")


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
        assert as_lists(features.compared_with(gig, 1, 0)) == {"reversed": [(10, 20)], "unmatched": []}

    def test_inversion_relative_to_another_sample(self):
        gig = graph((1, 0, 10, 0, 10), (1, 10, 20, 20, 10), (1, 20, 30, 20, 30), (2, 0, 30, 0, 30))
        assert as_lists(features.compared_with(gig, 1, 2)) == {"reversed": [(10, 20)], "unmatched": []}
        assert as_lists(features.compared_with(gig, 2, 1)) == {"reversed": [(10, 20)], "unmatched": []}

    def test_insertion(self):
        # Genome 1 has 5 new positions, 10 to 15, inherited from no one
        gig = graph((1, 0, 10, 0, 10), (1, 15, 25, 10, 20), (2, 0, 20, 0, 20))
        assert as_lists(features.compared_with(gig, 1, 2)) == {"reversed": [], "unmatched": [(10, 15)]}
        # In genome 2's coordinates, the insertion is a point, so nothing is unmatched
        assert as_lists(features.compared_with(gig, 2, 1)) == {"reversed": [], "unmatched": []}

    def test_deletion_in_the_other(self):
        # Genome 2 has lost the root's positions 5 to 10
        gig = graph((1, 0, 20, 0, 20), (2, 0, 5, 0, 5), (2, 5, 15, 10, 20))
        assert as_lists(features.compared_with(gig, 1, 2)) == {"reversed": [], "unmatched": [(5, 10)]}

    def test_with_itself(self):
        gig = graph((1, 0, 10, 0, 10), (1, 10, 20, 20, 10))
        assert as_lists(features.compared_with(gig, 1, 1)) == {"reversed": [], "unmatched": []}

    def test_same_arrangement(self):
        gig = graph((1, 0, 20, 0, 20), (2, 0, 20, 0, 20))
        assert as_lists(features.compared_with(gig, 1, 2)) == {"reversed": [], "unmatched": []}

    def test_drawn_on_a_genome_map(self):
        gig = graph((1, 0, 10, 0, 10), (1, 10, 20, 20, 10), (1, 25, 35, 20, 30))
        ax = viz.plot_genome(gig.sequence_length(1), features.compared_with(gig, 1, 0))
        assert [len(c.get_paths()) for c in ax.collections] == [1, 1, 1]


class TestHomologousIntervals:
    def test_forward_and_reversed(self):
        # Genome 1 has positions 10 to 20 of the root reversed; genome 2 doesn't
        gig = graph((1, 0, 10, 0, 10), (1, 10, 20, 20, 10), (1, 20, 30, 20, 30), (2, 0, 30, 0, 30))
        starts, ends = features.homologous_intervals(gig, 2, 0, 12, 18)
        assert (starts.tolist(), ends.tolist()) == ([12], [18])
        starts, ends = features.homologous_intervals(gig, 1, 0, 12, 18)
        assert (starts.tolist(), ends.tolist()) == ([18], [12])  # (reversed: from 18 back to 12)

    def test_with_itself(self):
        gig = graph((1, 0, 20, 0, 20))
        starts, ends = features.homologous_intervals(gig, 1, 1, 5, 25)
        assert (starts.tolist(), ends.tolist()) == ([5], [20])  # (clipped to the genome)

    def test_several_regions(self):
        # Regions given in any order, overlapping, are each mapped once
        gig = graph((1, 0, 10, 0, 10), (1, 10, 20, 20, 10), (1, 20, 30, 20, 30))
        homology = gig.find_homology(1, 0)
        starts, ends = features.intervals_from_homology(homology, [(22, 28), (2, 6), (12, 16), (14, 18)])
        assert sorted(zip(starts.tolist(), ends.tolist())) == [(2, 6), (18, 12), (22, 28)]

    def test_across_an_indel(self):
        # Genome 1 has 5 new positions, 10 to 15: the root's 5 to 20 are two intervals of it
        gig = graph((1, 0, 10, 0, 10), (1, 15, 25, 10, 20))
        starts, ends = features.homologous_intervals(gig, 1, 0, 5, 20)
        assert (starts.tolist(), ends.tolist()) == ([5, 15], [10, 25])


class TestPainted:
    def test_one_founder(self):
        gig = graph((1, 0, 20, 0, 20))
        assert as_lists(features.painted(gig, 1, [0])) == {0: [(0, 20)]}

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
        assert as_lists(features.painted(gig, 3, [1, 2])) == {1: [(0, 8)], 2: [(8, 20)]}
        # Painted by an older ancestor of both founders, all of genome 3 descends from it
        assert as_lists(features.painted(gig, 3, [0])) == {0: [(0, 20)]}

    def test_founder_painted_by_itself(self):
        gig = graph((1, 0, 20, 0, 20), (2, 0, 20, 0, 20))
        assert as_lists(features.painted(gig, 1, [1, 2])) == {1: [(0, 20)]}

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
        assert as_lists(features.painted(gig, 3, [1, 2])) == {1: [(0, 20)]}
        assert as_lists(features.painted(gig, 3, [1, 2], chromosome=1)) == {2: [(0, 20)]}

    def test_new_material_not_painted(self):
        gig = graph((1, 0, 10, 0, 10), (1, 15, 25, 10, 20))
        assert as_lists(features.painted(gig, 1, [0])) == {0: [(0, 10), (15, 25)]}

    def test_drawn_with_founder_ids_in_the_legend(self):
        gig = graph((1, 0, 20, 0, 20))
        ax = viz.plot_genome(20, features.painted(gig, 1, [0]))
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ["0"]
