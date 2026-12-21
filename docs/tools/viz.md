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

(sec_tools_viz)=

# Visualisation

The `giglib.tools.viz` module draws genomes, how they are inherited, and their homology:
*genome maps* of one genome or a stack of several, and *inheritance plots* of a few genomes in rows
(below), and the homology between two genomes, as a homology plot (akin to a dot plot, but of
homology by descent rather than sequence similarity: {func}`~giglib.tools.viz.plot_homology`) or a
matrix ({func}`~giglib.tools.viz.plot_homology_matrix`), for which see the examples in the
{ref}`homology design note <sec_design_homology>`. Pages that use each plot are listed
{ref}`below <sec_tools_viz_used>`, and the decisions behind them are in the {ref}`visualisation
design note <sec_design_visualisation>`. Like the rest of `giglib.tools`, it is experimental, and it
needs matplotlib, which _giglib_ itself doesn't.

## Genome maps

A *genome map* is a genome drawn as a bar, with its *features* (what is annotated on it, e.g.
its microsatellites and centromere) at their positions along it. The features are given as a
mapping from each kind of feature to the starts and ends of its intervals, so any kind can be
drawn; {func}`~giglib.tools.viz.loci_features` gives those of a genome in a simulation with
microsatellites, and {ref}`giglib.tools.features <sec_tools_features>` those found from homology:
{func}`~giglib.tools.features.compared_with` those found from a
genome's homology with another (where it is reversed, as in an inversion, or missing, as
at an indel: see the examples for {ref}`inversions <sec_tools_simulation_one_break>` and
{ref}`small indels <sec_tools_simulation_indels_backward>`). {func}`~giglib.tools.features.painted`
paints a genome by the founder each part descends from (see the examples with
{ref}`no recombination <sec_tools_simulation_no_recombination>` and
{ref}`one crossover <sec_tools_simulation_one_break>`). {func}`~giglib.tools.viz.plot_genomes`
draws several genomes one above another, with bands joining their homologous segments
({ref}`below <sec_tools_viz_stacks>`). {func}`~giglib.tools.viz.plot_inheritance` draws genomes in rows, e.g. a small pedigree, with a
band for each iedge joining a child to its parent (see the {ref}`example <sec_examples_homology>`
of finding homology), or schematics of a few genomes ({ref}`below <sec_tools_viz_inheritance>`).

Here is a genome after 10 generations of a {ref}`forward simulation with microsatellites
<sec_tools_simulation_microsatellites_forward>`, from founders simulated by msprime, with 100
microsatellites at random positions, and a centromere of 300 repeat units (of 171 positions) in
the middle. All the features are drawn, and `left` and `right` choose the part shown, so the
lower panel zooms in on the centromere (and an interactive plot, e.g. with `%matplotlib widget`
in Jupyter, can be zoomed and panned). The genome is white, and its repeat arrays are shades of
grey: each microsatellite is a band across the genome, as wide as it is long, darker for longer
repeat units, and the centromere is the darkest, and narrower, like a constriction; in the upper
panel the microsatellites are all much narrower than a pixel, so all are drawn as lines of the
same width, and their lengths only show when zoomed in:

```{code-cell}
import matplotlib.pyplot as plt
import numpy as np

from giglib.tools import viz
from giglib.tools.simulation.microsatellites_backward import microsatellites_tree_sequence
from giglib.tools.simulation.microsatellites_forward import DTWF_microsatellite_sim

length = 500_000
rng = np.random.default_rng(1)
positions = sorted(rng.choice(np.arange(1050, length, 100), size=100, replace=False).tolist())
loci = [(x, str(rng.choice(["AC", "AT", "CAG", "GATA"]))) for x in positions]
ts = microsatellites_tree_sequence(
    10, length, loci, max_units=20, population_size=1e4,
    recombination_rate=1e-8, mutation_rate=1e-4, random_seed=1,
)
sim = DTWF_microsatellite_sim(
    [], mutation_rate=0.01, min_chain_length=20_000, max_gap=100, sample_crossovers=True,
    centromere=(250_500, 171, 300), centromere_rate=0.5, centromere_mean_units=5,
)
gig = sim.run_from_tree_sequence(ts, dict(loci), 10, random_seed=1)

u = gig.sample_nodes().ids[0]  # a genome of the last generation
features = viz.loci_features(sim.loci, u)
fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 3.5))
viz.plot_genome(gig.sequence_length(u), features, ax=top)
viz.plot_genome(gig.sequence_length(u), features, left=230_000, right=320_000, ax=bottom, legend=False)
top.indicate_inset_zoom(bottom, edgecolor="black")
fig.tight_layout()
```

(sec_tools_viz_channels)=

### How features are drawn

Each kind of information has its own visual channel, so that several (e.g. indels,
microsatellites, the centromere and founders) can be drawn in one figure without clashing:

| Channel | Shows |
|---|---|
| A white bar, with an outline | the genome; its ends are the chromosome ends |
| Greys, as bands across the bar | repeat arrays: microsatellites, darker for longer repeat units (grouped by unit length in the legend) |
| The darkest grey, as a band narrower than the bar (the bar pinched) | the centromere |
| Marks, extending above and below the bar (black by default; `marks`) | small events that must stand out however short, e.g. indels |
| Chevrons along a feature (thin forwards, bold reversed), for a kind with a reversed interval in the plot (its intervals then all have them) | direction, e.g. of an inverted region; in {func}`~giglib.tools.viz.plot_genomes` and {func}`~giglib.tools.viz.plot_inheritance`, also the direction of the material relative to the first genome drawn, wherever it is reversed in any genome (`directions=True` everywhere, `False` nowhere) |
| Colours, filling the bar | similarity, e.g. which founder each part descends from (a painting) |
| Black outlines (optional; `outline`) | picking out features drawn over a painting, e.g. microsatellites |
| Arrows, blocks with a pointed end (optional; `arrows`) | features and their direction, e.g. the copies of genes at a structurally variable locus |
| Bands between genomes | homology or inheritance, crossing over where reversed, coloured where they join features of the same kind |

Colour is kept for similarity: repeat arrays are grey, and marks black, so that e.g. founders
can each have a colour. Features narrower than a pixel (e.g. all the microsatellites of a
chromosome-scale map) are drawn without antialiasing, so all are one pixel wide, rather than
bolder or fainter depending on where they fall; their lengths show when zoomed in.

For example, a genome painted by the two founders it descends from, with its microsatellites
(outlined), its centromere, its indels (as marks), and a region that is reversed (shown only by its
chevrons, over the painting):

```{code-cell}
features = {
    "founder 1": ([0], [5900]),  # (the parts descended from each founder: the crossover is outside the centromere)
    "founder 2": ([5900], [10000]),
    "microsatellite": {
        "2 bp repeat": ([800, 3100, 7400], [860, 3140, 7480], viz.unit_shade(2)),
        "3 bp repeat": ([1900, 6300], [1990, 6360], viz.unit_shade(3)),
        "4 bp repeat": ([8600], [8720], viz.unit_shade(4)),
    },
    "centromere": ([4400], [5600]),
    "indel": ([1200, 2650, 2700, 6900, 9300], [1203, 2652, 2701, 6904, 9302]),
    "reversed region": ([3900], [2300]),  # (its end before its start)
}
founder_colours = viz.founder_colours([1, 2])
colours = {"founder 1": founder_colours[1], "founder 2": founder_colours[2], "reversed region": "none"}
_, ax = plt.subplots(figsize=(10, 2.6))
viz.plot_genome(10000, features, ax=ax, colours=colours, outline={"microsatellite"}, marks={"indel"});
```

(sec_tools_viz_stacks)=

## Stacks of genomes

{func}`~giglib.tools.viz.plot_genomes` draws a few genomes one above another, with a band joining
each segment of a genome to the segment of the next with which it is homologous (found with
{meth}`~giglib.Graph.find_homology`): a homology plot unrolled into a line, for several genomes at
once. Each end of a segment is joined to the homologous end of the other, so a band whose homology
is reversed crosses over, and an inversion shows as a twist. Where a band joins features of the
same kind in both genomes (only where both have them), it is drawn in a light shade of their
colour, e.g. the same founder in two paintings. The bands are translucent, so where several
overlap (e.g. from the copies of a duplicated region to one region of the next genome) they are
darker. The genomes are aligned at their left ends (sharing an axis of positions), or with
`align`, at their centres or right ends, when each genome's ends are labelled with its own
positions instead.

Here, five genomes descend from one ancestor, with genomes like it between those with structural
variants: one with an inversion (its region's bands cross over), one with a tandem duplication, a
copy-number variant (the region of the genomes next to it is joined to both copies), and one with
a deletion (no band where the region is missing). Each region, found in every genome from its
position in the ancestor with {func}`~giglib.tools.features.homologous_intervals`, has a colour,
as do the bands joining it:

```{code-cell}
import giglib as gigl
from giglib.tools.features import homologous_intervals

tables = gigl.Tables()
tables.nodes.add_row(1)  # the ancestor (node 0), of 1000 positions, then five genomes
genomes = [tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE) for _ in range(5)]
# Each genome's iedges from the ancestor, as (child_left, child_right, parent_left, parent_right)
inherited = [
    [(0, 100, 0, 100), (100, 300, 300, 100), (300, 1000, 300, 1000)],  # positions 100-300 inverted
    [(0, 1000, 0, 1000)],
    [(0, 850, 0, 850), (850, 1050, 650, 850), (1050, 1200, 850, 1000)],  # 650-850 duplicated
    [(0, 1000, 0, 1000)],
    [(0, 380, 0, 380), (380, 900, 480, 1000)],  # 380-480 deleted
]
for u, iedges in zip(genomes, inherited):
    for child_left, child_right, parent_left, parent_right in iedges:
        tables.iedges.add_row(
            u, 0, child_left=child_left, child_right=child_right, parent_left=parent_left, parent_right=parent_right
        )
tables.sort()
gig = tables.graph()
regions = {"inverted region": (100, 300), "deleted region": (380, 480), "duplicated region": (650, 850)}
features = {
    u: {name: homologous_intervals(gig, u, 0, left, right) for name, (left, right) in regions.items()} for u in genomes
}
colours = {"inverted region": "C1", "duplicated region": "C2", "deleted region": "C4"}
_, ax = plt.subplots(figsize=(10, 4))
# (outlined, so that the two copies of the duplicated region are seen to be two)
viz.plot_genomes(gig, genomes, features=features, colours=colours, outline={"duplicated region"}, ax=ax);
```

(sec_tools_viz_inheritance)=

## Inheritance plots

{func}`~giglib.tools.viz.plot_inheritance` can also draw schematics of a few genomes. Here, an
ancestor's transposable element (TE) is copied into a repeat region of its child, and a
descendant then loses the copy's flanks. The bands can be all drawn (left), or only where they
join features (right, following the TE). The iedge of the copy is drawn as a dotted line
(`lines`), rather than a wide band across the plot, and with `label_ends=False` and the rows
aligned at their left ends, the plot is uncluttered. More, such as notes or arrows, can be drawn
at the places given by {func}`~giglib.tools.viz.inheritance_layout`: position `p` of genome `u`
is at `layout[u][0] + p`, and its bar is from `layout[u][1]` up 0.3.

```{code-cell}
import giglib as gigl

tables = gigl.Tables()
A = tables.nodes.add_row(2)  # an ancestor, 100 long
I = tables.nodes.add_row(1)  # its child, with a copy of A's TE (10-20) inserted at 50
D = tables.nodes.add_row(0)  # a descendant of I, without 40-50 and 60-70 of I
tables.iedges.add_row(I, A, child_left=0, child_right=50, parent_left=0, parent_right=50)
copy = tables.iedges.add_row(I, A, child_left=50, child_right=60, parent_left=10, parent_right=20)
tables.iedges.add_row(I, A, child_left=60, child_right=110, parent_left=50, parent_right=100)
tables.iedges.add_row(D, I, child_left=0, child_right=40, parent_left=0, parent_right=40)
tables.iedges.add_row(D, I, child_left=40, child_right=50, parent_left=50, parent_right=60)
tables.iedges.add_row(D, I, child_left=50, child_right=90, parent_left=70, parent_right=110)
tables.validate()
gig = tables.graph()

features = {
    A: {"repeat region": ([40], [80]), "TE": ([10], [20])},
    I: {"repeat region": ([40], [90]), "TE": ([10, 50], [20, 60])},
    D: {"repeat region": ([40], [70]), "TE": ([10, 40], [20, 50])},
}
rows = [[A], [I], [D]]
labels = {A: "Ancestor", I: "Insertion", D: "Descendant"}
colours = {"repeat region": "tab:purple", "TE": "tab:orange"}
fig, axes = plt.subplots(1, 2, figsize=(10, 2.5))
for ax, bands in zip(axes, ["all", "features"]):
    viz.plot_inheritance(
        gig, rows, features=features, labels=labels, bands=bands, lines=[copy], align="left",
        label_ends=False, colours=colours, ax=ax, legend=False,
    )
    ax.set_title(f'bands="{bands}"')
layout = viz.inheritance_layout(gig, rows, align="left")
x, y = layout[D]
axes[1].annotate("flanks deleted", (x + 90, y), xytext=(0, -4), textcoords="offset points", ha="right", va="top")
fig.tight_layout()
```

### Drawing on top

Anything else can be drawn on the same axes, at the places given by
{func}`~giglib.tools.viz.inheritance_layout`, called with the same `rows`, `chromosome` and `align` as
`plot_inheritance`. Here, one position is traced down three genomes, whose insertions upstream of
it move it along: its position in each genome is found from the first, with
{func}`~giglib.tools.features.homologous_intervals`, and drawn as dots, joined by a dotted line,
over bars with nothing between them (`bands="none"`):

```{code-cell}
tables = gigl.Tables()
A, B, C = (tables.nodes.add_row(t) for t in (2, 1, 0))
# 5 new positions are inserted at 20 in B, and another 5 at 10 in C
tables.iedges.add_row(B, A, child_left=0, child_right=20, parent_left=0, parent_right=20)
tables.iedges.add_row(B, A, child_left=25, child_right=105, parent_left=20, parent_right=100)
tables.iedges.add_row(C, B, child_left=0, child_right=10, parent_left=0, parent_right=10)
tables.iedges.add_row(C, B, child_left=15, child_right=110, parent_left=10, parent_right=105)
gig = tables.graph()

rows = [[A], [B], [C]]
_, ax = plt.subplots(figsize=(8, 2.5))
viz.plot_inheritance(
    gig, rows, labels={A: "", B: "", C: ""}, bands="none", align="left", label_ends=False, legend=False, ax=ax
)
layout = viz.inheritance_layout(gig, rows, align="left")
points = []
for u in (A, B, C):
    (start,), _ = homologous_intervals(gig, u, A, 40, 41)  # (the position homologous to A's 40)
    x, y = layout[u]
    points.append((x + start + 0.5, y + 0.15))  # (the middle of the position, and of the bar)
ax.plot(*zip(*points), ":", color="goldenrod", linewidth=2, marker="o", markersize=12);
```

More schematics drawn in this way, with notes, arrows and brackets, are in the
{ref}`annotations design note <sec_design_annotations>`, whose code can be shown and copied.

(sec_tools_viz_used)=

## Where the plots are used

More examples, in context:

| Plot | Used in |
|---|---|
| {func}`~giglib.tools.viz.plot_genome` | the simulations: {ref}`no recombination <sec_tools_simulation_no_recombination>`, {ref}`one crossover <sec_tools_simulation_one_break>`, {ref}`small indels <sec_tools_simulation_indels_backward>`, and microsatellites {ref}`backward <sec_tools_simulation_microsatellites_backward>` and {ref}`forward <sec_tools_simulation_microsatellites_forward>` in time; {ref}`sec_design_annotations` |
| {func}`~giglib.tools.viz.plot_genomes` | an {ref}`inversion <sec_tools_simulation_one_break>` |
| {func}`~giglib.tools.viz.plot_inheritance` | {ref}`finding homology <sec_examples_homology>` (with the segments of each record drawn on top), {ref}`sec_design_tracing`, {ref}`finding homology quickly <sec_design_finding_homology>` (with lineages drawn on top), and the schematics of {ref}`sec_design_annotations` |
| {func}`~giglib.tools.viz.plot_homology` | {ref}`the concepts <sec_concepts_homology>`, {ref}`examples <sec_examples>`, the {ref}`homology <sec_design_homology>`, {ref}`recombination <sec_design_recombination>` and {ref}`finding homology quickly <sec_design_finding_homology>` design notes, and the {ref}`single-origin simulation <sec_tools_simulation_single_origin>` |
| {func}`~giglib.tools.viz.plot_homology_matrix` | the {ref}`homology design note <sec_design_homology>`, and the {ref}`single-origin simulation <sec_tools_simulation_single_origin>` |

```{eval-rst}
.. automodule:: giglib.tools.viz
  :members:
```
