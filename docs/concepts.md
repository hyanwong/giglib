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
so that “edge annotations” can specify different parent and child left/right coordinates.
The resulting structure is comparable to an ARG, but is capable of representing
arbitrarily complex patterns of genetic inheritance.

Because a GIG records where each piece of DNA came from, even when it has been moved, copied or
inverted, it can be used to find **homology**: the regions of two genomes that descend from the
same region of a common ancestor. In a standard ARG, homologous positions are simply those at the
same coordinate, but in a GIG, finding them means tracing ancestry back through the graph. This is
one of the main things a GIG adds, and it can be used e.g. to decide where crossovers can happen between
genomes that differ in structure. This is why _giglib_ provides built-in ways to find and plot homology
(see {ref}`below <sec_concepts_homology>`). A GIG is thus the genealogical counterpart of a
**pangenome graph**. In a pangenome graph, homology is built in: homologous sequences share the
same nodes. In a GIG, it comes from shared ancestry.

The Genetic Inheritance Graph Library (giglib) is a proof-of-concept implementation of the idea
behind GIGs, and is inspired by the standard [tskit](https://tskit.dev) ARG library. It is based on
a series of concepts that are still being developed, such as how to find homology quickly, place
crossovers, or simplify a GIG: see the {ref}`design notes <sec_design>`, each of which says whether
its ideas are proposed, accepted or implemented.

## Details

In [`tskit`](https://tskit.dev) we use edge annotations to describe which pieces of DNA are inherited in terms of a left and right coordinate.
In giglib, this is extended to track the L & R in the edge *child*, and the L & R in the edge *parent* separately.
The left and right values in each case refer to the coordinate system of the child and parent respectively.

```{note}
For terminological clarity, we switch to using the term interval-edge (`iedge`)
to refer to what is normally called an `edge` in a *tskit* Tree Sequence.
In a graph, an *edge* is usually the link between a parent and a child. But a child often
inherits several separate pieces of its parent's genome (e.g. either side of a recombination
breakpoint, or of a deletion), so one parent-child link corresponds to several intervals. As in
_tskit_, each row of the iedges table is one of these intervals, repeating the parent and child
in every row: in database terms, the table is *denormalised*, rather than having one table of
parent-child links and another of their intervals. This makes the intervals above or below a
node quick to find and process, which is what most algorithms need. So an iedge is one interval
of a graph edge, with its coordinates in both the child and the parent. (If needed, the iedges
that belong to the same graph edge can be given the same `edge` ID.)
```

Separating child from parent coordinates means that some of _tskit_'s machinery, such as the edge
indexes used to iterate over local trees, doesn't apply, so _giglib_ has its own indexes (see
{ref}`sec_design_storage`). The concept of a local tree in a GIG is complicated (see {issue}`35`).

## Structural variation

Below are some examples of how different sorts of structural variation can be encoded. These correspond to the
schematic below:

![GIG schematic](_static/schematic.png)

### Inversions

The easiest example is an inversion. This would be an iedge like

```
{parent: P, child: C, child_left: 6, child_right: 14, parent_left: 14, parent_right: 6}
```

There is a subtle gotcha here, because intervals in a GIG, as in _tskit_, are treated as half-closed
(i.e. do not include the position given by the right coordinate). When we invert an interval, it
therefore does not include the *left* parent coordinate, but does include the *right* parent coordinate.
Any transformed position is thus out by one. Or to put it another way, an inversion specified
by child_left=0, child_right=3, parent_left=3, parent_right=0 transforms the points
0, 1, 2 to 2, 1, 0: although the *interval* 0, 3 is transformed to 0, 3., the *point* 0 is transformed
to position 2, not position 3. See
[here](https://github.com/hyanwong/giglib/issues/41#issuecomment-1858530867)
for more discussion. In _giglib_, all mapping of positions and intervals through iedges is done by
a {class}`~giglib.PositionMap`, which handles this difference between positions and the ends of
intervals.

### Duplications

A tandem duplication is represented by two iedges, one for each duplicated region:

```
{parent: P, child: C, child_left: 10, child_right: 20, parent_left: 10, parent_right: 20}
{parent: P, child: C, child_left: 20, child_right: 30, parent_left: 10, parent_right: 20}
```

Or one of the iedges could represent a non-adjacent duplication (e.g. corresponding to a transposable element):
```
{parent: P, child: C, child_left: 25, child_right: 35, parent_left: 10, parent_right: 20}
```

### Deletions

A deletion simply occurs when no material from the parent is transmitted to any of its children (and the coordinate system is shrunk)

```
# Deletion of parental region from 5-15
{parent: P, child: C, child_left: 0, child_right: 5, parent_left: 0, parent_right: 5}
{parent: P, child: C, child_left: 5, child_right: 10, parent_left: 15, parent_right: 20}
```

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
duplicated in an older ancestor `R`, and `v` also has an inversion:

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

ax = viz.plot_homology(tables.copy().graph(), u, v)
ax.set_xlabel("position in genome u")
ax.set_ylabel("position in genome v")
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
parent and child coordinates, as above: this keeps each genome's coordinates matching the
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
