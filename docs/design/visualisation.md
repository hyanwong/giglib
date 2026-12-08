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

(sec_design_visualisation)=

# Visualising genome structure

**Status: Proposed; views 1 and 2 implemented** ({ref}`sec_tools_viz`). How to draw the structure of genomes (chromosome ends, centromere,
microsatellites, and later transposable elements and exons) for one genome, for a few genomes
side by side, and as a summary of many genomes, without a reference. Related: {issue}`78` (ideas
for visualisation tools), {ref}`sec_design_annotations` (where the features come from),
{issue}`6` (converting a GIG to a pangenome graph), and {issue}`10` (the HAL format, for alignments
of many genomes).

## Summary

- **Three views:** a *genome map* of one genome (its features drawn along it), a *stack* of a few genomes with their shared
  features linked, and a *consensus* view summarising many genomes.
- **The consensus view needs a common coordinate, which a reference-free GIG doesn't have.** The
  features that every genome has exactly once, in the same order (*landmarks*: here, the
  microsatellites and the centromere), provide one: each is placed at its mean position across the genomes, and each genome is mapped
  onto these *consensus coordinates* piecewise linearly, between features.
- **Consensus coordinates are only for plotting:** they summarise a set of genomes, change with that
  set, and are never stored in the graph or used by an algorithm.
- **Cheap:** the views use the features' positions in each genome (e.g.
  {attr}`~giglib.tools.simulation.microsatellites_forward.DTWF_microsatellite_sim.loci`), not
  homology, so averaging over thousands of genomes costs about as much as reading their loci.
- **Computing and drawing are separate:** the consensus coordinates are a tested function that
  returns arrays, and the plots are thin matplotlib functions in `giglib.tools` that take an
  `ax` and return it, as {func}`giglib.tools.viz.plot_homology` does, so that views can be combined
  (e.g. a genome map above a homology plot, sharing its horizontal axis).

## What is shown

A genome is drawn as a horizontal bar, of its length (e.g. the furthest position of its iedges, as
the simulators find it), with its *features* (what is annotated on it) on it: a *genome map*. Each
kind of information has its own visual channel, so that several (e.g. indels, microsatellites, the
centromere, founders, and later TEs and CNVs) can be drawn in one figure without clashing:

| Channel | Shows | Status |
|---|---|---|
| A white bar, with an outline | the genome; its ends are the chromosome ends | implemented |
| Greys, as bands across the bar | repeat arrays: microsatellites, darker for longer repeat units (grouped by unit length in the legend) | implemented |
| The darkest grey, as a band narrower than the bar (the bar pinched) | the centromere | implemented |
| Marks, extending above and below the bar (black by default) | small events that must stand out however short, e.g. indels | implemented |
| Chevrons along a feature (thin forwards, bold reversed), for a kind with a reversed interval in the plot (its intervals then all have them) | direction, e.g. of an inverted region, or of a TE copy | implemented |
| Colours, filling the bar | similarity: which founder each part descends from (a painting), and later TE families and the copies in a CNV | paintings implemented; TEs and CNVs proposed |
| Black outlines (optional) | picking out features drawn over a painting, e.g. microsatellites | implemented |
| Bands between genomes (view 2) | homology, crossing over where reversed, coloured where they join features of the same kind | implemented |

For example, a genome painted by the two founders it descends from, with its microsatellites
(outlined), its centromere, its indels (as marks), and a region that is reversed (shown only by its
chevrons, over the painting):

```{code-cell}
:tags: [hide-input]

import matplotlib.pyplot as plt

from giglib.tools import viz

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

And a stack of genomes (view 2, below), all descended from one ancestor, with genomes like it
between those with structural variants: one with an inversion (its region's bands cross over), one
with a tandem duplication, a copy-number variant (the region of the genomes next to it is joined
to both copies), and one with a deletion (no band where the region is missing). Each region, found
in every genome from its position in the ancestor with
{func}`~giglib.tools.features.homologous_intervals`, has a colour, as do the bands joining it:

```{code-cell}
:tags: [hide-input]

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

Colour is kept for similarity: repeat arrays are grey, and marks black, so that founders, TE
families and the copies in a CNV can each have a colour. Features narrower than a pixel (e.g. all
the microsatellites of a chromosome-scale map) are drawn without antialiasing, so all are one pixel
wide, rather than bolder or fainter depending on where they fall; their lengths show when zoomed in.

## View 1: a genome map

Each feature at its position in that genome. This needs nothing new: the positions are those that
the simulator records (`sim.loci[u]`, or `sim.loci.arrays(u)` as arrays). Implemented as
{func}`giglib.tools.viz.plot_genome`.

## View 2: a stack of genomes

A few genomes (say 2 to 20), one per row, with each feature linked to the same feature in the next
row by a band (as in a synteny plot). The rows can be aligned at their left ends, or at a chosen
feature (e.g. the centromere, so both arms are readable). Length differences then show as slanted
bands, and a change in the size of a microsatellite as a band that widens or narrows.

The features alone link the rows cheaply. Optionally, the homology between adjacent rows could be
drawn too, as bands for its blocks (found with {meth}`~giglib.Tables.find_homology`, one call per
pair of adjacent rows), which would show the indels and rearrangements between the features: a
homology plot ({func}`giglib.tools.viz.plot_homology`) unrolled into a line, for several genomes at once.

Implemented with the homology bands, as {func}`giglib.tools.viz.plot_genomes`: each end of
a segment is joined to the homologous end of the other, so a band whose homology is reversed
crosses over, and an inversion shows as a twist. Where a band joins features of the same kind in
both genomes (only where both have them), it is drawn in a light shade of their colour, e.g. the
same founder in two paintings, so the bands also link features, as first proposed. Features can
also have a direction (an interval whose end is before its start is reversed, drawn with
chevrons), e.g. the region homologous to part of an ancestor
({func}`~giglib.tools.features.homologous_intervals`), or be drawn only as chevrons over a
painting. The bands are translucent, so where several overlap (e.g. from the copies of a
duplicated region to one region of the next genome) they are darker. The rows are aligned at their
left ends (sharing an axis of positions), or with `align`, at their centres or right ends, when
each genome's ends are labelled with its own positions instead; aligning at a feature (e.g. the
centromere) is still to do.

A variant, {func}`giglib.tools.viz.plot_inheritance`, draws genomes in rows, several to a row
(e.g. a small pedigree), with a band for each iedge joining a child to its parent, rather than
homology between neighbours. It is a separate function, rather than an option of `plot_genomes`,
so that each keeps a simple layout; both draw their bars and bands with the same private helpers,
so they look alike. {func}`giglib.tools.viz.inheritance_layout` gives where each genome is drawn,
so that more can be drawn on top (as in the {ref}`example <sec_examples_homology>` of finding
homology, which colours the segments of each record of homology).

The same function draws schematics, e.g. for the design notes ({ref}`example
<sec_tools_viz_inheritance>`). Its bands are coloured where they join features, as in
`plot_genomes`, and `bands="features"` draws only those parts, so that one region can be followed
down the rows. The iedges chosen in `lines` are drawn as dotted lines instead, between the middles
of their intervals (e.g. a transposed copy, whose band would cross the plot). They are chosen by
iedge ID, which is exact (one parent and child can have several iedges) and known when a
schematic is built. A function choosing how to draw each iedge would be more general, but no
figure needs it yet. Notes and arrows are left to matplotlib, at the places given by
`inheritance_layout`.

## View 3: a consensus of many genomes

### Consensus coordinates

A *landmark* is a feature that every genome has exactly once, in the same order along the genome.
The microsatellites and the centromere of the forward microsatellite simulator are landmarks, as it
has no duplications or deletions of whole loci, and crossovers are allelic, so never change the
order; they differ between genomes only in position and length. Locus `k` is the same feature in
every genome, so:

1. **The consensus position of a landmark** is the mean of its start across the genomes, and its
   consensus length the mean of its length. The chromosome ends are landmarks too (position 0, and
   the mean genome length).
2. **Each genome is mapped onto consensus coordinates piecewise linearly:** each landmark onto its
   consensus interval, and each stretch between two landmarks onto the stretch between their
   consensus intervals, scaled by the ratio of their lengths. A position within a microsatellite
   maps in the same way, so a unit's place in the array is kept proportionally.
3. **The map is monotone,** because each landmark ends at or before the start of the next in every
   genome, so also on average. Positions in the same order in a genome are in the same order in
   consensus coordinates. The intervals are half-open, so a position is in exactly one landmark
   or stretch, and a stretch of length zero (two landmarks that are adjacent in this genome, but
   not in others) contains no positions. Consensus coordinates are continuous (not integers), so
   the inverse (the position in a genome that a consensus coordinate corresponds to) is defined
   too, except that the consensus interval of a stretch of length zero all maps to the single
   break between its two landmarks.

If all the genomes are identical, the map is the identity. Otherwise, a position between two
landmarks is placed in proportion to the length of the stretch, so an indel of length `d` in a
stretch of length `L` misplaces the positions of that stretch by at most `d`. With a microsatellite
every 2 kb, as in the simulations so far, this is far below what a plot of a chromosome can show.

### What is averaged

- **Each landmark's spread:** drawn at its consensus position, with whiskers for the spread of its
  position, and a band (quantiles) or small violin for its length. E.g. the spread of centromere
  sizes as a population drifts.
- **Density tracks:** anything with positions in each genome, mapped to consensus coordinates and
  counted in bins, e.g. indels, crossovers in recent generations, or (later) transposable element
  insertions, drawn as a histogram or heat strip under the consensus genome map. Each must be
  identified correctly: e.g. an indel is a join between two consecutive iedges of a genome *with
  the same parent* (and parent chromosome) at which the parent's coordinates jump (a deletion, or a
  duplication if they jump back), or a gap between iedges (inserted material). A join between
  iedges with different parents is a crossover, and the parents' coordinates differ there because
  of earlier indels, not one at the crossover. After simplification, an iedge can span many
  generations, so its joins count the indels since the kept ancestor. Alternatively, a simulator
  can record its events as it makes them.
- **Features that aren't landmarks,** because genomes have different numbers of copies of them: a
  polymorphic insertion (0 or 1 copies), or any feature in a copy-number variant (e.g. an exon in a
  region duplicated or deleted by non-allelic homologous recombination, NAHR). Each copy is placed
  at its consensus position (mapped from its genome), and the feature is drawn with the
  distribution of its copy number (e.g. the fraction of genomes with 0, 1 and 2 copies), as opacity,
  height, or a small bar chart.

### Cost

The landmark positions are arrays, per genome, of the offsets the simulators keep already (see
`Loci`), so the consensus is a mean over a matrix of genomes by landmarks, and mapping a genome is
a search in its landmarks (with `numpy.searchsorted`). This is cheap per genome, but the matrix for
20,000 genomes with 25,000 landmarks each has 500 million entries, so the means are computed
genome by genome, or from a random subset of genomes (a few hundred are enough for means and
quantiles).

### A pangenome graph, in general

Consensus coordinates are the simplest case of a pangenome graph: when every genome has the same
landmarks in the same order, its graph is a single chain, varying only in the lengths of its
segments, and a linear layout of that chain is the consensus. What the consensus can't show (copy
number variants, polymorphic insertions, inversions) is what a pangenome graph represents, as
loops, bubbles and reversed traversals. So the general consensus view is a drawing of a pangenome
graph, at one of two levels:

- **Of sequence** ({issue}`6`): nodes are stretches of sequence shared by descent. Building it
  needs the homology between all the genomes, which is the expensive case ({issue}`308`), so it
  waits for that conversion.
- **Of features:** nodes are the features (landmarks, transposable element copies, exons) and the
  stretches between them, and edges are the adjacencies of the genomes, with the number of genomes
  using each. This is coarse, but can be built from the annotations alone, without homology.

**GFA is the interface.** Either graph could be written as GFA, with a path for each genome, so
that any pangenome viewer can draw it, and viewers can be swapped without changing _giglib_. No
Python library draws pangenome graphs as figures (Python tools such as gfagraphs parse GFA, and
PanGraphViewer is an interactive application), so the targets are:

- **`odgi viz`** (part of the C++ odgi toolkit), which draws a static image with a row for each
  path along a linear layout of the graph (found by `odgi sort`), binned to fit long genomes: the
  general form of the consensus view. A _giglib_ function could write the GFA to a temporary
  file, run `odgi sort` and `odgi viz` (if installed: an optional dependency, like msprime, with
  tests skipped without it), and show the PNG they make (e.g. with matplotlib's `imshow`, so it
  fits the same `ax` convention).
- **Interactive viewers** for exploring a graph, such as PanGraphViewer (Python, which can overlay
  BED or GFF annotations on the graph), GfaViz or Bandage, given the GFA file.

Consensus coordinates come first, as they need neither a graph nor an external tool.

## API

Implemented in `giglib.tools.viz` (drawing) and `giglib.tools.features` (finding features from
homology), which are separate so that computing features doesn't need matplotlib, and so that
all the choices of how to draw (e.g. colours) are in one place; a separate package (e.g.
`gigviz`) may follow. The plots take *features*, rather than a `Loci`, so that they don't depend
on the microsatellite simulator, and other kinds (exons, transposable elements, the annotations of
{ref}`sec_design_annotations`) can be added without changing them: a mapping from each kind of
feature to its intervals in one genome, as arrays of starts and ends (optionally with a colour for
the kind), or to a group of such kinds.

In `giglib.tools.viz`:

- `plot_genome(length, features, ...)`: view 1, with `left` and `right` for the part shown, and
  options for colours, outlines, marks, the legend and the axis (e.g. for stacked genomes).
- `plot_genomes(gig, genomes, features=..., align=...)`: view 2.
- `plot_inheritance(gig, rows, ...)` and `inheritance_layout(gig, rows)`: genomes in rows (e.g. a
  pedigree), with a band (or with `lines`, a dotted line) for each iedge.
- `plot_homology(gig, u, v)` and `plot_homology_matrix(gig, u, v)`: the homology between two
  genomes, as a homology plot (akin to a dot plot) or a matrix.
- `loci_features(loci, u)`: the features of genome `u` in a `Loci` (its microsatellites, and its
  centromere if any), with each microsatellite's shade; `founder_colours(founders)`;
  `direction_handles()` (legend entries for the chevrons).

In `giglib.tools.features`: `homologous_intervals`, `compared_with` and `painted`.

Proposed, for view 3:

- `consensus(...)`: the consensus coordinates of the landmarks of a set of genomes, as an object
  holding the landmark arrays, with methods to map positions of a genome to consensus coordinates
  and back.
- `plot_consensus(consensus, *, tracks=(), ax=None)`: view 3, with optional density tracks given
  as positions per genome.

### Zooming

Building a zoomable interface is out of scope: existing tools do it.

- **Matplotlib** figures can be panned and zoomed in an interactive backend (a desktop window, or
  Jupyter with ipympl). Drawing all the features of a kind as one collection keeps this fast with
  tens of thousands of them. Switching between a density view and individual features as the
  visible range changes (with a callback on the axis limits) can be added if needed.
- **Static figures** (e.g. the executed docs) zoom with `left` and `right`, or with an overview
  and a zoomed inset (matplotlib's `indicate_inset_zoom`).
- **Genome browsers** (e.g. IGV or JBrowse 2, which have Jupyter wrappers) zoom properly, with
  tracks and search. As for graphs and GFA, writing the features in a standard format (BED or GFF,
  with each genome's own coordinates as its assembly, and consensus coordinates as another) lets
  them be used, without _giglib_ depending on them.
- **Zoomable HTML** (e.g. a Bokeh or Plotly renderer over the same features) is possible later,
  at the cost of an optional dependency.

## Steps

1. **View 1** (done): genome maps, as a visual check of the simulators, in their docs pages.
2. **View 2** (done): stacks of genomes, with homology bands.
3. **Consensus coordinates,** with tests: the identity for identical genomes, landmarks mapped
   exactly onto their consensus intervals, a monotone map, and mapping there and back.
4. **View 3,** with landmark spreads, then density tracks (indels first).

## Open questions

- **Structural variants reduce the landmarks.** A duplication or deletion (e.g. by NAHR) makes the
  features it covers vary in copy number, so they stop being landmarks, and inversions and
  translocations (e.g. in the single-origin simulator) can change the order of the rest. The
  consensus can use the features that are still single-copy and in a shared order, if enough are
  left (finding them is a longest-common-subsequence problem over the genomes), and the genomes
  in which the order is shared (with a count of those left out). Otherwise it needs a pangenome
  graph (above), or a coordinate found from homology, as in the HAL format ({issue}`10`). The same holds for
  `Loci` itself, which assumes that every genome has the same loci: a microsatellite in a duplicated
  region has two copies in some genomes, so the annotations that replace `Loci` need copy number.
- **Mean or median** for the consensus positions? The mean keeps the map monotone by construction;
  the median does too, for each landmark separately, but not necessarily the lengths between them.
- **Telomeres** aren't modelled. As repeat arrays at the chromosome ends (TTAGGG in vertebrates),
  they would be landmarks like any other, with their own length distribution.
- **Polymorphic features** (insertions) aren't landmarks, so need their own consensus position:
  that of their insertion point, mapped from the genomes that carry them.
- **Paintings and coloured features clash:** both fill the bar with colour, so a painting can't be
  drawn with TEs or CNVs coloured by family. The painting could become a thin strip above or below
  the bar, or be shown only through the bands of view 2, or in a separate panel.
- **Legends for families of features:** TEs and CNVs will need a legend of families (each a
  colour, perhaps with shades for the age of a copy), and a way to show copy number.

(sec_design_visualisation_examples)=

## Examples

Schematics of the kind used in the design notes, drawn with
{func}`~giglib.tools.viz.plot_inheritance`, so the code can be copied for others. Each is a small
GIG, whose features are found from the iedges with
{func}`~giglib.tools.features.homologous_intervals` (so the figure can't disagree with the
graph), and notes, arrows and brackets are added with matplotlib at the places given by
{func}`~giglib.tools.viz.inheritance_layout` (position `p` of genome `u` is at
`layout[u][0] + p`, and its bar is from `layout[u][1]` up 0.3). The first cell defines a helper
used by the others.

```{code-cell}
import matplotlib.pyplot as plt

import giglib as gigl
from giglib.tools import viz
from giglib.tools.features import homologous_intervals


def inherit(tables, child, parent, *pieces):
    # Add the iedges of child from parent, each piece being (child_left, child_right,
    # parent_left, parent_right), and return their IDs
    return [
        tables.iedges.add_row(child, parent, child_left=cl, child_right=cr, parent_left=pl, parent_right=pr)
        for cl, cr, pl, pr in pieces
    ]


TE_COLOUR, REGION_COLOUR, VALUE_COLOUR, NEW_COLOUR = "tab:orange", "tab:purple", "goldenrod", "tab:green"
```

### A TE moved into a centromere, then out again

A transposable element (TE) is cut and pasted into the centromere, then out of it again. Only the
TE's iedges are drawn, as dotted lines (`bands="none"`), and the notes on the right are added at
the right end of each bar.

```{code-cell}
tables = gigl.Tables()
A, B, C = (tables.nodes.add_row(t) for t in (2, 1, 0))
# B has A's TE (10-20) moved to 35-45, in the centromere; C has it moved again, to 70-80
te_in_B = inherit(tables, B, A, (0, 10, 0, 10), (10, 35, 20, 45), (35, 45, 10, 20), (45, 100, 45, 100))[2]
te_in_C = inherit(tables, C, B, (0, 35, 0, 35), (35, 70, 45, 80), (70, 80, 35, 45), (80, 100, 80, 100))[2]
gig = tables.graph()

features = {
    u: {"centromere": homologous_intervals(gig, u, A, 35, 65), "TE": homologous_intervals(gig, u, A, 10, 20)}
    for u in (A, B, C)
}
rows = [[A], [B], [C]]
labels = {A: "Original location", B: "Inserted into centromere", C: "Moved out again"}
_, ax = plt.subplots(figsize=(8, 2.5))
viz.plot_inheritance(
    gig, rows, features=features, labels=labels, bands="none", lines=[te_in_B, te_in_C], label_ends=False,
    colours={"centromere": REGION_COLOUR, "TE": TE_COLOUR}, outline={"TE"}, legend=False, ax=ax,
)
layout = viz.inheritance_layout(gig, rows)
for u, rate in [(A, "normal rate"), (B, "low rate"), (C, "normal rate")]:
    x, y = layout[u]
    ax.annotate(rate, (x + 100, y), xytext=(0, -2), textcoords="offset points", ha="right", va="top", fontsize=8)
plt.tight_layout()
```

### A position traced down the generations

The same position in three genomes, whose upstream insertions move it along. Nothing is drawn
between the genomes (`bands="none"`), and the position, found in each genome from its position in
the first, is drawn on top. The rows are of different lengths, aligned at their left ends: the
same `align` must be given to `inheritance_layout` as to `plot_inheritance`, for the dots to land
in the right places.

```{code-cell}
tables = gigl.Tables()
A, B, C = (tables.nodes.add_row(t) for t in (2, 1, 0))
# 5 new positions are inserted at 20 in B, and another 5 at 10 in C
inherit(tables, B, A, (0, 20, 0, 20), (25, 105, 20, 100))
inherit(tables, C, B, (0, 10, 0, 10), (15, 110, 10, 105))
gig = tables.graph()

rows = [[A], [B], [C]]
_, ax = plt.subplots(figsize=(8, 2.5))
viz.plot_inheritance(
    gig, rows, labels={A: "", B: "", C: ""}, bands="none", align="left", label_ends=False, legend=False, ax=ax
)
layout = viz.inheritance_layout(gig, rows, align="left")
points = []
for u in (A, B, C):
    (start,), _ = homologous_intervals(gig, u, A, 40, 41)
    x, y = layout[u]
    points.append((x + start + 0.5, y + 0.15))
ax.plot(*zip(*points), ":", color=VALUE_COLOUR, linewidth=2, marker="o", markersize=12)
```

### A new value, inherited from then on

A value is set on a region in one genome, and inherited by its descendant, in which a deletion
upstream has moved it along. Only the band of the region is drawn (`bands="features"`).

```{code-cell}
tables = gigl.Tables()
A, B, C = (tables.nodes.add_row(t) for t in (2, 1, 0))
inherit(tables, B, A, (0, 100, 0, 100))
inherit(tables, C, B, (0, 20, 0, 20), (20, 90, 30, 100))  # (B's 20-30 deleted)
gig = tables.graph()

features = {u: {"new value": homologous_intervals(gig, u, B, 40, 60)} for u in (B, C)}
rows = [[A], [B], [C]]
_, ax = plt.subplots(figsize=(8, 3))
viz.plot_inheritance(
    gig, rows, features=features, labels={A: "Ancestor", B: "Change", C: "Descendant"}, bands="features",
    align="left", label_ends=False, colours={"new value": VALUE_COLOUR}, legend=False, ax=ax,
)
x, y = viz.inheritance_layout(gig, rows, align="left")[B]
ax.annotate(
    "new value", (x + 50, y + 0.3), xytext=(x + 50, y + 0.75), ha="center", va="center",
    arrowprops={"arrowstyle": "->", "color": VALUE_COLOUR, "linewidth": 2},
)
ax.set_title("The new value is inherited from then on");
```

### A TE inserted into a region, then its flanks deleted

A TE is moved into a region (e.g. of low recombination), and its descendant then loses the
region around it: does the TE keep the value it adopted there (see {ref}`sec_design_annotations`)?
The bands join the TE and the region (`bands="features"`), and the TE's move is a dotted line.

```{code-cell}
tables = gigl.Tables()
A, B, C = (tables.nodes.add_row(t) for t in (2, 1, 0))
# B has A's TE (10-20) moved to 45-55, inside the region; C has lost B's 30-45 and 55-80
te_in_B = inherit(tables, B, A, (0, 10, 0, 10), (10, 45, 20, 55), (45, 55, 10, 20), (55, 100, 55, 100))[2]
inherit(tables, C, B, (0, 30, 0, 30), (30, 40, 45, 55), (40, 60, 80, 100))
gig = tables.graph()

features = {
    u: {"region": homologous_intervals(gig, u, A, 40, 80), "TE": homologous_intervals(gig, u, A, 10, 20)}
    for u in (A, B, C)
}
rows = [[A], [B], [C]]
_, ax = plt.subplots(figsize=(8, 3))
viz.plot_inheritance(
    gig, rows, features=features, labels={A: "Ancestor", B: "Insertion", C: "Descendant"}, bands="features",
    lines=[te_in_B], align="left", label_ends=False, colours={"region": REGION_COLOUR, "TE": TE_COLOUR},
    legend=False, ax=ax,
)
x, y = viz.inheritance_layout(gig, rows, align="left")[C]
ax.annotate("flanks deleted", (x + 60, y + 0.15), xytext=(8, 0), textcoords="offset points", va="center")
ax.set_title("Does the TE keep the value it adopted?");
```

### A TE inside a region of low recombination

The same move, between a parent and a child, with a bracket under the region of the child, which
now includes the TE.

```{code-cell}
tables = gigl.Tables()
P, C = tables.nodes.add_row(1), tables.nodes.add_row(0)
te = inherit(tables, C, P, (0, 10, 0, 10), (10, 45, 20, 55), (45, 55, 10, 20), (55, 100, 55, 100))[2]
gig = tables.graph()

features = {
    u: {"region": homologous_intervals(gig, u, P, 40, 80), "TE": homologous_intervals(gig, u, P, 10, 20)}
    for u in (P, C)
}
rows = [[P], [C]]
_, ax = plt.subplots(figsize=(8, 2.3))
viz.plot_inheritance(
    gig, rows, features=features, labels={P: "Parent", C: "Child"}, bands="none", lines=[te],
    label_ends=False, colours={"region": REGION_COLOUR, "TE": TE_COLOUR}, legend=False, ax=ax,
)
x, y = viz.inheritance_layout(gig, rows)[C]
starts, ends = features[C]["region"]  # (in two parts, either side of the TE)
left, right = min(starts), max(ends)
bracket = [(x + left, y - 0.05), (x + left, y - 0.12), (x + right, y - 0.12), (x + right, y - 0.05)]
ax.plot(*zip(*bracket), color=REGION_COLOUR, linewidth=2)
ax.text(x + (left + right) / 2, y - 0.17, "low recombination throughout, including the TE", ha="center", va="top")
ax.set_ylim(-0.3, 2);
```

### An insertion inside a TE copy

A genome with a copy of an ancestral TE (300 positions long), split by an insertion, drawn as a
band from each part of the copy to the TE. The genome's flanks, and the inserted sequence, come
from another genome that isn't drawn (so their iedges aren't either).

```{code-cell}
tables = gigl.Tables()
T, F, G = tables.nodes.add_row(1), tables.nodes.add_row(1), tables.nodes.add_row(0)
inherit(
    tables, G, T, (50, 150, 0, 100), (200, 400, 100, 300),  # the TE copy, in two parts
)
inherit(tables, G, F, (0, 50, 0, 50), (150, 200, 50, 100), (400, 450, 100, 150))  # flanks and insertion
tables.sort()
gig = tables.graph()

features = {
    T: {"TE": homologous_intervals(gig, T, T, 0, 300)},
    G: {"TE": homologous_intervals(gig, G, T, 0, 300), "insertion": ([150], [200])},
}
rows = [[T], [G]]
_, ax = plt.subplots(figsize=(8, 2.3))
viz.plot_inheritance(
    gig, rows, features=features, labels={T: "Ancestral TE", G: ""}, label_ends=False,
    colours={"TE": TE_COLOUR, "insertion": NEW_COLOUR}, legend=False, ax=ax,
)
x, y = viz.inheritance_layout(gig, rows)[T]
ax.text(x + 150, y + 0.15, "300 bp", ha="center", va="center", color="white", fontweight="bold")
x, y = viz.inheritance_layout(gig, rows)[G]
ax.annotate("insertion", (x + 175, y + 0.3), xytext=(x + 175, y + 0.6), ha="center", va="bottom",
            arrowprops={"arrowstyle": "-", "color": NEW_COLOUR, "linewidth": 2});
```
