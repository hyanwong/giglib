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

(sec_concepts)=

# Concepts

Recombinant genealogies in the form of Ancestral Recombination Graphs (ARGs) can't
encode complex genomic rearrangements that generate structural variation.
Structural variants (SVs) are increasingly seen as important both within and, especially,
between species.

A (generalised) genetic inheritance graph (or GIG) extends the concept of an ARG
so that the (left, right) genomic interval associated with an edge in the graph can be
different for a parent compared to a child. The resulting structure is like an ARG,
but is capable of representing arbitrarily complex patterns of genetic inheritance. It can
be thought of as the genealogical counterpart of a **pangenome graph**.

Because a GIG records where each piece of DNA came from, even when it has been moved, copied or
inverted, it can be used to find **homology**: the regions of two genomes that descend from the
same region of a common ancestor. Homologous positions in a standard ARG are simply those at the
same coordinate; in a GIG they must be found by tracing ancestry back through the graph.
Homology can be used e.g. to decide where crossovers can happen, so _giglib_ provides built-in ways
for simulators to find and plot homology (see {ref}`below <sec_concepts_homology>`).

The Genetic Inheritance Graph Library (giglib) is a proof-of-concept implementation of the idea
behind GIGs, and is inspired by the standard [tskit](https://tskit.dev) ARG library. It is based on
a series of concepts that are still being developed, such as how to find homology quickly, place
crossovers, or simplify a GIG: see the {ref}`design notes <sec_design>`, each of which says whether
its ideas are proposed, accepted or implemented.

## Details

In [`tskit`](https://tskit.dev) we annotate {ref}`edges<tskit:sec_data_model_definitions_edge>`
with a left and right coordinate to describe which pieces of DNA have been inherited.
In giglib, this is extended to track the left and right in the coordinate system of the edge's *child*,
and the left and right in that of the edge's *parent*.

```{note}
For terminological clarity, we switch to using the term interval-edge (`iedge`)
to refer to what _tskit_ instead calls an `edge`. This makes the point that
in the inheritance graph an edge is a link from child to parent, but can
contain several genomic intervals (e.g. either side of a deletion). Each row of the
iedges table stores one of these intervals, repeating the child and parent if necessary.
In database terms, this is a single *denormalised* table, rather than a separate table of
child-parent links and another of their intervals. As in tskit, having a single table
makes the intervals above or below a node quick to find and process, which is what most
algorithms need (if required, _giglib_ allows iedges that belong to the same child-parent
link to be given the same `edge` ID.)
```

_Giglib_ has a set of indexes to locate the iedges above a node, which allow efficient traversal
up the graph (see {ref}`sec_design_tracing`). A GIG also has *local trees*, the genealogies of
single positions, but they differ from _tskit_'s: their nodes are positions of genomes rather than
whole genomes, and as genomes don't share coordinates, they can't be listed in order along the
genome (see {ref}`sec_concepts_local_trees`).

## Structural variation

Below are some examples of how different sorts of structural variation can be encoded. These correspond to the schematic below (note that node numbers are shown as uppercase letters to avoid confusion with genomic positions).

[![GIG schematic](_static/schematic.png)](_static/schematic.pdf)

(Click the schematic for a PDF version.)

### Inversions

The easiest example is an inversion. As illustrated in node H above, this is an iedge like

```
{child: H, parent: E, child_left: 10, child_right: 20, parent_left: 20, parent_right: 10}
```

There is a subtle gotcha here, because intervals in a GIG, as in _tskit_, are treated as half-closed
(i.e. do not include the position given by the right coordinate). When we invert an interval, it
therefore does not include the *left* parent coordinate, but does include the *right* parent coordinate.
Any transformed position is thus out by one. Or to put it another way, an inversion specified
by child_left=0, child_right=3, parent_left=3, parent_right=0 transforms the points
0, 1, 2 to 2, 1, 0: although the *interval* [0, 3) is transformed to (3, 0], the *point* 0 is transformed
to position 2, not position 3. See
[here](https://github.com/hyanwong/giglib/issues/41#issuecomment-1858530867)
for more discussion. In _giglib_, all mapping of positions and intervals through iedges is done by
a {class}`~giglib.PositionMap`, which handles this difference between positions and the ends of
intervals.

### Duplications

Tandem duplications are often caused by unequal crossover rather than an instantaneous duplication process. This is shown
in the diagram above, where a region corresponding to the dark outlined (middle) arrow is duplicated in node F through non-allelic homologous recombination (NAHR) between genomes C and D (the actual non-allelic homologous regions are marked with a dotted line).

Note, however, that it is also possible to represent a intantaneous duplication in a GIG by defining two iedges pointing to the
same region of a parent. An example (not shown in the schematic) would be a copy-and-paste transposable element at positions 600-900 of a parent Y, copied to positions 2000-2300 in its child X, encoded as

```
{child: X, parent: Y, child_left: 600, child_right: 900, parent_left: 600, parent_right: 900}
{child: X, parent: Y, child_left: 2000, child_right: 2300, parent_left: 600, parent_right: 900}
```

### Deletions

A deletion simply occurs when a region of the parent is not transmitted to the child (and the child's
coordinate system is shrunk), as shown above in genome I:

```
# Deletion of parental region from 12-27
{child: I, parent: F, child_left: 0, child_right: 12, parent_left: 0, parent_right: 12}
{child: I, parent: F, child_left: 12, child_right: 25, parent_left: 27, parent_right: 40}
```

### A real example: the human amylase locus

GIGs are not only for simulations: they can store any structural variation found in real
genomes, as long as an ancestry for it can be given (e.g. inferred from the data, or proposed as a
hypothesis). Real loci often combine all of the kinds above. At the human amylase locus, studied by
{cite:t}`bolognini2024amylase`, units of about 30 kb, each carrying a copy of one of the genes AMY1,
AMY2A or AMY2B, have been duplicated, deleted and inverted, many times over, giving haplotypes with
from 1 to 9 copies of AMY1. The ready-made example {func}`giglib.examples.amylase` is a
simplified version of the paper's haplotypes. In it, each haplotype is recorded as inheritance of
the units of an ancestral haplotype, so a duplication is two iedges from the same parental interval,
an inverted copy is an iedge whose parent interval runs backwards, and a deletion is a gap between
iedges. Every copy of every gene, including inverted and partial copies, can then be traced back to
the gene in the ancestor, and the genealogy of the unique flanks is recorded alongside. Here are
its haplotypes, drawn from the ancestral units they inherit, with arrows showing their direction:

```{code-cell}
:tags: [hide-input]
import matplotlib.pyplot as plt

import giglib.examples
from giglib.tools import annotations, viz

gig = giglib.examples.amylase()
units = annotations.anchored(gig, "amylase_units")
samples = [int(u) for u in gig.sample_nodes(time=0).ids]
found = annotations.descent(gig, units, nodes=samples)
colours = {
    "left flank": "0.8",
    "AMY2B unit": "#f0a050",
    "link": "#4a7fb5",
    "spacer": "#f5dc82",
    "AMY2A unit": "#9ed69a",
    "AMY1 unit": "#d9403a",
    "right flank": "0.35",
}
longest = max(gig.sequence_length(u) for u in samples)
fig, axes = plt.subplots(len(samples), 1, figsize=(10, 0.45 * len(samples)), sharex=True)
for i, (u, ax) in enumerate(zip(samples, axes)):
    # Each copy of each unit, as an interval from its start to its end (backwards if inverted)
    features = {}
    for unit, pieces in zip(units, found[u]):
        reversed_ = [piece.to_node.sign < 0 for piece in pieces]
        starts = [p.segment.right if r else p.segment.left for p, r in zip(pieces, reversed_)]
        ends = [p.segment.left if r else p.segment.right for p, r in zip(pieces, reversed_)]
        features[unit.info["name"]] = (starts, ends)
    viz.plot_genome(
        gig.sequence_length(u),
        features,
        right=longest * 1.1,
        ax=ax,
        colours=colours,
        arrows=list(colours),
        outline=list(colours),
        legend=i == 0,
        xaxis=i == len(samples) - 1,
    )
    ax.set_frame_on(False)
    ax.text(gig.sequence_length(u) + longest * 0.01, 0.5, gig.nodes[u].metadata["structure"], va="center")
plt.show()
```

The examples page {ref}`describes this example in more detail <sec_examples_gigs_amylase>`, and
draws the haplotypes beside the genealogy of the flank.

(sec_concepts_homology)=

## Homology

In a GIG, genomes can have different lengths and different arrangements, so a position's
coordinate says little about which positions of another genome it corresponds to. Instead, each
position can be traced back through the iedges to its position in each ancestor: two positions are
**homologous** if they trace back to the same position in a common ancestor. This is homology by
descent, recorded in the graph, rather than similarity of sequence.

Homology is easiest to see in a *homology plot* (akin to a dot plot, which shows the similarity of
two sequences, rather than their homology by descent), which draws each homologous segment of two
genomes as a line, at its position in one genome (horizontally) and in the other (vertically).
Here, genomes `u` and `v` inherit from a common ancestor `P`, which has a copy of a region that was
duplicated in an older ancestor `R`, and `v` also has an inversion. The inheritance plot on the left
shows how each genome inherits from its parent, with each copy of the duplicated region outlined in
orange and the region inverted in `v` in dark red, and the homology plot of `u` and `v` is on the right:

```{code-cell}
:tags: [hide-input]

import matplotlib.pyplot as plt

import giglib as gigl
from giglib.tools import viz

tables = gigl.Tables()
R = tables.nodes.add_row(3)  # an old ancestor, 40 positions long
P = tables.nodes.add_row(1)  # the common ancestor of u and v
u = tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
v = tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
# P has a tandem duplication of R's positions 10-20 (so is 50 positions long)
tables.iedges.add_row(P, R, child_left=0, child_right=20, parent_left=0, parent_right=20)
tables.iedges.add_row(P, R, child_left=20, child_right=30, parent_left=10, parent_right=20)
tables.iedges.add_row(P, R, child_left=30, child_right=50, parent_left=20, parent_right=40)
# u inherits P unchanged, and v has an inversion of P's positions 35-45
tables.iedges.add_row(u, P, child_right=50)
tables.iedges.add_row(v, P, child_left=0, child_right=35, parent_left=0, parent_right=35)
tables.iedges.add_row(v, P, child_left=35, child_right=45, parent_left=45, parent_right=35)
tables.iedges.add_row(v, P, child_left=45, child_right=50, parent_left=45, parent_right=50)
tables.sort()
tables.validate()

gig = tables.copy().graph()
duplicated = ([10, 20], [20, 30])  # the two copies of R's positions 10-20, in P, u and v
features = {
    R: {"duplicated": ([10], [20])},
    P: {"duplicated": duplicated, "inverted in v": ([35], [45])},
    u: {"duplicated": duplicated, "inverted in v": ([35], [45])},
    v: {"duplicated": duplicated, "inverted in v": ([35], [45])},
}
colours = {"duplicated": "tab:orange", "inverted in v": "darkred"}
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [3, 2]})
viz.plot_inheritance(
    gig, [[R], [P], [u, v]], features=features, labels={R: "R", P: "P", u: "u", v: "v"},
    colours=colours, outline=["duplicated"], label_ends=False, legend=False, ax=left,
)
viz.plot_homology(gig, u, v, ax=right)
right.set_xlabel("position in genome u")
right.set_ylabel("position in genome v")
fig.tight_layout()
plt.show()
```

The lines are coloured by the time of the most recent common ancestor (MRCA) of each pair of
segments. Most of the homology runs along the diagonal, through `P`, as `u` and `v` share most of
their genome in the same order. The region inverted in `v` runs the other way (from top left to
bottom right). The two copies of the duplicated region are also homologous to each other, but
more distantly, through the older ancestor `R`, so they appear as lighter lines off the diagonal.
So a GIG records homology at different levels, as for the members of a gene family: each copy's
closest homologue is the matching copy in the other genome, and the other copy is a more remote
homologue.

The same principle extends to the whole genome. If all DNA descends from a single origin, every
position is homologous to every other at some level: the question is not *whether* two positions
are homologous, but how long ago their lineages met. This differs from the usual view, in sequence
alignment and pangenome graphs, in which homology is a yes or no, and positions that are too
distantly related to align count as unrelated. A GIG can record homology at every level, from
the allelic homology of a recent common ancestor to the remote homology through duplications
long ago, all in one graph. The {ref}`single origin simulation <sec_tools_simulation_single_origin>`
grows genomes in this way, from a single ancestral position, and shows the nested levels of
homology that result.

See {ref}`finding homology <sec_usage_homology>` for how to find it, {ref}`the homology tools <sec_tools_homology>` for tools that
build on it (e.g. joining homology into chains, to decide where crossovers can happen), and
{ref}`the homology design note <sec_design_homology>` for the design.

(sec_concepts_local_trees)=

### Local trees

As in an ARG, a GIG has local trees. Each position of a genome has a single parent position, so
following it back in time gives a single *lineage* ({meth}`~giglib.Tables.lineage`). The **local
tree** of a base in an ancestor is the genealogy of every copy of that base in the samples: its
root is the ancestral base, its tips are the copies, and its other nodes are the positions that
the lineages of the copies pass through on the way up to the root (some of which are where they
merge).

With no structural variation, this is the usual local tree of a tree sequence (as in _tskit_):
every genome has each base once, at the same coordinate, so the tree has at most one node per
genome, and the trees can be listed in order along the genome, changing only at recombination
breakpoints. With structural variation, local trees can be more complex. Their nodes are positions
of genomes, not whole genomes: after a recent duplication, for example, two positions of the same
sample can both be tips of the same tree, and a genome can be a branch point at some of its
positions but not at others (which is why {meth}`~giglib.Tables.simplify` keeps or bypasses a node
region by region). And as genomes don't share coordinates, there is no single order of trees along
the genome. At the extreme, in a GIG that grows from a single ancestral base (as in the
{ref}`single-origin simulation <sec_tools_simulation_single_origin>`), every position of every
sample descends from that base, so its local tree is the whole GIG.

{meth}`~giglib.Graph.tree_below` gives the local tree below a base of any genome, as a
{class}`~giglib.LocalTree` (see {ref}`sec_design_local_trees`). It is common to want the local tree at a position of a sample, which is not an
ancestor. Then, ascend the sample's lineage at that position, either to its top (where it has no
parent) or to a chosen ancestor (e.g. of a certain age, or the MRCA with another sample), and take
the base reached as the root of the local tree. Stopping at an ancestor gives only the part of the
tree below it.

## Mutations

Genetic differences caused by mutation are not needed to find common ancestry, or to deduce
homology. However, it can be useful to output actual DNA bases (e.g. A, C, G or T) from a GIG,
in which case *mutations* need to be placed upon it. Mutations are stored in a mutations table. Since a GIG has no shared coordinate system, there is
no sites table: each mutation records its position in the coordinates of the node it lies above.
The allele of any genome at a position is given by the most recent mutation above it, found by
tracing the position up through the iedges (see {meth}`~giglib.Graph.allele_at` and
{meth}`~giglib.Graph.haplotype`). There is no per-site ancestral state: instead, an ancestral state is
given by a mutation above a root. Positions with no mutations above them are treated as missing
data.

Each mutation is at a single position, and never changes the coordinate system. A mutation's
derived state is usually a single base, but can be any string, so small insertions (e.g. `A` →
`ATTG`) and deletions (e.g. `A` → `` ) *can* be represented as mutations. However, it is
preferable to represent indels, like other structural variants, using iedges with different
child and parent coordinates, as above: this keeps each genome's coordinates matching the
bases in its sequence.

Alleles inherited through an inversion are read from the opposite strand, so are complemented
(e.g. `A` → `T`, or `ATTG` → `CAAT`) when decoded, using the map in `tables.allele_complements`.
Alleles that cannot be complemented using the map (e.g. `0`, `1`, or any other character not in
the map) are left unchanged.

See {ref}`sec_design_mutations` for the full design, and the reasons behind it.

## Simulations

Giglib does not provide explicit functions for simulating genomes.
Instead, it is intended to be a base library for those who want to build their own
genealogical simulators. Unlike _tskit_, which also serves backward-time (coalescent) simulators,
it is aimed mainly at *forward-time* simulation, in which structural variants arise as events at
births: its tables can be traced up through, e.g. to find homology, while a simulation is adding to
them, because each child's iedges are added together, in order, when it is born (see
{ref}`sec_design_tracing`).

Nevertheless, in the same way as for [tskit](https://tskit.dev),
it is relatively easy to build a basic forward-time genealogical
simulator using this library, and some simple ones are provided in the experimental
{ref}`giglib.tools.simulation <sec_tools_simulation>` module. See {ref}`sec_usage_simulations`
for more.
