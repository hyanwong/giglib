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
centromere, founders, and later TEs and CNVs) can be drawn in one figure without clashing, and
colour is kept for similarity: repeat arrays are grey, and marks black, so that founders, TE
families and the copies in a CNV can each have a colour. The channels implemented, with examples,
are listed in {ref}`sec_tools_viz_channels`. Still proposed: colours for TE families and for the
copies in a CNV, and chevrons for the direction of a TE copy.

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

Implemented with the homology bands, as {func}`giglib.tools.viz.plot_genomes` (see
{ref}`sec_tools_viz_stacks`). Bands that join features of the same kind are coloured, so the
bands also link features, as first proposed. Aligning the rows at a feature (e.g. the centromere)
is still to do.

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

The functions implemented are documented in {ref}`sec_tools_viz` (views 1 and 2, inheritance
plots, homology plots and matrices) and {ref}`sec_tools_features`.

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
