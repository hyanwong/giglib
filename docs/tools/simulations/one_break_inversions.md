---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.12
    jupytext_version: 1.9.1
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

(sec_tools_simulation_one_break)=

# One crossover, avoiding inversions

`DTWF_one_break_no_rec_inversions_slow_sim` is a forward-time simulator (see
{ref}`sec_tools_simulation`) with recombination. Each meiosis has one crossover, placed by
using {meth}`~giglib.Tables.find_homology` to find all the positions in the two parent genomes
that are homologous, and choosing one pair of them at random. If those positions are in
opposite orientations (i.e. in an inversion relative to each other), the simulator picks another
pair, so it never recombines across an inversion. After 20 tries without finding positions in the
same orientation, it raises an error.

This is the complete but slow way to place a crossover: every meiosis finds all the homology
between the two parents, which takes time proportional to the length of their genomes (and
grows as their ancestry does). It is kept as a reference: without structural variants, its
results are identical to those of a simple _tskit_ forward simulator (which the tests check).
There are much faster ways, which only look at the homology near a proposed break
({func}`~giglib.tools.recombination.sample_crossover`, used by the
{ref}`microsatellite simulator <sec_tools_simulation_microsatellites_forward>` with
`sample_crossovers=True`; see the {ref}`design note on finding homology <sec_design_finding_homology>`).

The first generation has a common ancestor, at time +inf, through which its genomes are
homologous (see {ref}`sec_tools_simulation`), so converting the result to a tree sequence needs
a finite time for it.

A small population (3 diploids, for 3 generations), so that its trees can be drawn:

```{code-cell}
from giglib.tools.simulation.one_break_inversions import DTWF_one_break_no_rec_inversions_slow_sim

simulator = DTWF_one_break_no_rec_inversions_slow_sim()
gig = simulator.run(num_diploids=3, seq_lens=[100], gens=3, random_seed=2)
print(f"{len(gig.nodes)} nodes and {len(gig.iedges)} iedges")
```

Without structural variants, it can be converted to a tree sequence. Each crossover in the
ancestry of the last generation starts a new tree. Here they are simplified to the genomes of
the last generation (labelled with their IDs in the GIG), keeping the founders (the first
generation) at the roots, each in its own colour; the founders' common ancestor at time +inf is
removed first, with {meth}`~giglib.Tables.decapitate`, so that the founders are the roots.
Scroll sideways to see all the trees:

```{code-cell}
:tags: [hide-input]

from IPython.display import HTML, display
from matplotlib.colors import to_hex

from giglib.tools import viz
from giglib.tools.features import homologous_intervals, painted

last_generation = gig.sample_nodes(time=0).ids
founders = [u.id for u in gig.nodes if u.time == 3]  # the first generation
# Paint each genome by founder (drawn below), and give colours to the founders from which any
# of them descends (not all founders do)
paintings = {u: painted(gig, u, founders) for u in last_generation}
ancestral = sorted({f for painting in paintings.values() for f in painting})
colours = viz.founder_colours(ancestral)
tables = gig.dump_tables()
node_map = tables.decapitate(4)  # (removes only the founders' common ancestor)
ts = tables.graph().to_tree_sequence()
ts, ts_map = ts.simplify([node_map[u] for u in last_generation], keep_input_roots=True, map_nodes=True)
# (decapitating and simplifying renumber the nodes: label the genomes and founders with their
# IDs in the GIG, and colour the founders)
kept_founders = [f for f in founders if ts_map[node_map[f]] != -1]
labels = {int(ts_map[node_map[u]]): str(u) for u in [*last_generation, *kept_founders]}
# (the SVG is in the page, and its style would apply to the whole page, so is limited to
# these trees by their ID)
style = "".join(f"#one_crossover_trees .n{ts_map[node_map[f]]} > .sym {{fill: {to_hex(colours[f])}}}" for f in kept_founders)
svg = ts.draw_svg(
    size=(170 * ts.num_trees, 230),  # (wide enough for each tree, scrolling sideways)
    node_labels=labels,
    style=style,
    y_axis=True,
    root_svg_attributes={"id": "one_crossover_trees"},
)
display(HTML(f'<div style="overflow-x: auto">{svg}</div>'))
```

Painting the genomes of the last generation by the founder that each part descends from
({func}`~giglib.tools.features.painted`), in the founders' colours, on {ref}`genome maps
<sec_tools_viz>`, summarises the same: each genome is a mosaic of parts of several
founders, with a junction at a crossover in its ancestry wherever the founder changes (compare
with {ref}`no recombination <sec_tools_simulation_no_recombination>`, where each chromosome
descends from one founder):

```{code-cell}
import matplotlib.pyplot as plt

from matplotlib.patches import Patch

fig, axes = plt.subplots(len(last_generation), 1, figsize=(8, 2.5), sharex=True)
for u, ax in zip(last_generation, axes):
    last = ax is axes[-1]
    viz.plot_genome(gig.sequence_length(u), paintings[u], ax=ax, colours=colours, legend=False, xaxis=last)
    ax.set_ylabel(f"genome {u}", rotation=0, ha="right", va="center")
# One legend for all the genomes: the founders from which any part of them descends
handles = [Patch(color=colours[f], label=str(f)) for f in ancestral]
fig.legend(handles=handles, title="founder ID", loc="center left", bbox_to_anchor=(0.92, 0.5), frameon=False);
```

## An inversion

The simulator doesn't create inversions itself: it only avoids crossing over in them. Here, half
of the founders' genomes inherit positions 100 to 200 from their common ancestor in reverse
(by overriding {meth}`~giglib.tools.simulation.one_break_inversions.DTWF_one_break_no_rec_inversions_slow_sim.add_founder_iedges`),
so carry an inversion relative to the others:

```{code-cell}
class FoundersWithInversion(DTWF_one_break_no_rec_inversions_slow_sim):
    inversion = (100, 200)

    def add_founder_iedges(self, u, chromosome, length):
        if u % 2 == 0:  # (the founders are nodes 1, 2, ...: the common ancestor is node 0)
            super().add_founder_iedges(u, chromosome, length)
            return
        left, right = self.inversion
        # Three iedges from the common ancestor: the middle one is reversed (its parent
        # interval runs from right to left)
        for child_left, child_right, parent_left, parent_right in [
            (0, left, 0, left),
            (left, right, right, left),
            (right, length, right, length),
        ]:
            self.add_iedge_row(
                u,
                self.grand_mrca,
                child_left=child_left,
                child_right=child_right,
                parent_left=parent_left,
                parent_right=parent_right,
                child_chromosome=chromosome,
                parent_chromosome=chromosome,
            )


simulator = FoundersWithInversion()
gig = simulator.run(num_diploids=10, seq_lens=[300], gens=5, random_seed=1)
```

The inverted region of each genome is homologous to positions 100 to 200 of the founders' common
ancestor, which {func}`~giglib.tools.features.homologous_intervals` finds, with its direction:
reversed in the genomes that carry the inversion. Here are two genomes of the last generation
that carry it, between two that don't, drawn with {func}`~giglib.tools.viz.plot_genomes`: each
is painted by the founder that each part descends from, and the inverted region is shown by
chevrons, pointing the other way (and bold) in the genomes that carry it. The bands join the
homologous segments of each pair of genomes, in the founder's colour where both descend from the
same founder; they cross over between a genome that carries the inversion and one that doesn't:

```{code-cell}
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from giglib.tools import viz
from giglib.tools.features import homologous_intervals, painted


def region(u):
    # The region of u homologous to the inverted region of the founders' common ancestor
    left, right = FoundersWithInversion.inversion
    return homologous_intervals(gig, u, simulator.grand_mrca, left, right)


def carries_inversion(u):
    starts, ends = region(u)
    return any(ends < starts)


# Two genomes of the last generation that carry the inversion, between two that don't
carriers = [u for u in gig.sample_nodes().ids if carries_inversion(u)]
others = [u for u in gig.sample_nodes().ids if not carries_inversion(u)]
genomes = [others[0], carriers[0], carriers[1], others[1]]
founders = [u.id for u in gig.nodes if u.time == 5]  # the first generation
paintings = {u: painted(gig, u, founders) for u in genomes}
ancestral = sorted({f for painting in paintings.values() for f in painting})
colours = {**viz.founder_colours(ancestral), "inverted region": "none"}  # (only chevrons)
features = {u: {**paintings[u], "inverted region": region(u)} for u in genomes}
ax = viz.plot_genomes(gig, genomes, features=features, colours=colours, legend=False)
handles = [Patch(color=colours[f], label=str(f)) for f in ancestral]
founder_legend = ax.legend(
    handles=handles, title="founder ID", loc="upper left", bbox_to_anchor=(1, 1), frameon=False
)
ax.add_artist(founder_legend)  # (so that the second legend doesn't replace it)
# A legend of the chevrons, just below the founders' (found once that is drawn)
ax.figure.canvas.draw()
below = founder_legend.get_window_extent().transformed(ax.transAxes.inverted()).y0
directions = viz.direction_handles("normal\norientation", "inverted\norientation")
ax.legend(handles=directions, numpoints=4, loc="upper left", bbox_to_anchor=(1, below), frameon=False);
```

Note that no crossover between a genome that carries the inversion and one that doesn't (here,
red and orange) can be placed within the inverted region, so the genomes that carry it inherit
it whole; but such crossovers can be placed outside it, as in the ancestry of genome 104, which
has orange after its inverted region.

```{eval-rst}
.. automodule:: giglib.tools.simulation.one_break_inversions
  :members:
```
