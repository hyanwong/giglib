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

(sec_examples)=

# Examples

These examples are run when the documentation is built, so they always work with the current
version of _giglib_.

(sec_examples_wright_fisher)=

## A simple Wright-Fisher simulation

This is a minimal forward-time Wright-Fisher simulation, similar to the simplest example in the
_tskit_ [forward simulation tutorial](https://tskit.dev/tutorials/forward_sims.html). There are
`N` (haploid) genomes in each of `G` generations. Each genome in a new generation inherits from
a randomly chosen parent in the previous generation.

```{code-cell}
import numpy as np
import giglib as gigl


def sim_wright_fisher(N, G, random_seed=None):
    rng = np.random.default_rng(random_seed)
    tables = gigl.Tables()
    parent_ids = [tables.nodes.add_row(G, flags=gigl.NODE_IS_SAMPLE) for _ in range(N)]

    for g in reversed(range(G)):
        child_ids = [tables.nodes.add_row(g, flags=gigl.NODE_IS_SAMPLE) for _ in range(N)]
        for child in child_ids:
            tables.iedges.add_row(child, rng.choice(parent_ids))
        parent_ids = child_ids

    tables.sort()
    return tables.graph()


gig = sim_wright_fisher(N=4, G=8, random_seed=2)
print(len(gig.nodes), "nodes and", len(gig.iedges), "iedges")
```

Since no coordinates are given to `tables.iedges.add_row(child, parent)`, each iedge covers
position 0 only (as for the default sequence length of 1 in _msprime_). Every node is marked as a
sample, so that all of them are kept. For simplicity, this example doesn't simplify the tables as
it goes, which most forward simulations would want to do every few generations (see
{meth}`~giglib.Tables.simplify`, and {ref}`sec_tools_simulation_realistic_start` for how the
simulators in `giglib.tools` do it).

Each position in a genome has at most one parent, so we can trace the lineage of a genome back
through the generations by following the iedges above it:

```{code-cell}
u = gig.sample_nodes(time=0)[0]
lineage = [u.id]
while len(iedges := gig.iedges_for_child(lineage[-1])) > 0:
    lineage.append(iedges[0].parent)
print("Lineage of node", u.id, ":", lineage)
```

There are no rearrangements, so the GIG can be converted to a tree sequence. Here we simplify it
to the final generation, and draw the genealogy:

```{code-cell}
ts = gig.to_tree_sequence().simplify(gig.sample_nodes(time=0).ids)
print(ts.draw_text())
```

(sec_examples_recombination)=

## Adding recombination

To simulate a genome of length `L` with recombination, each child inherits the left part of its
genome from one parent, and the right part from another, using `child_left` and `child_right`.
As the parent coordinates are not given, they default to the child's, so these are ordinary
recombinations, without any structural variation.

```{code-cell}
def sim_wright_fisher_recombination(N, G, L, random_seed=None):
    rng = np.random.default_rng(random_seed)
    tables = gigl.Tables()
    parent_ids = [tables.nodes.add_row(G, flags=gigl.NODE_IS_SAMPLE) for _ in range(N)]

    for g in reversed(range(G)):
        child_ids = [tables.nodes.add_row(g, flags=gigl.NODE_IS_SAMPLE) for _ in range(N)]
        for child in child_ids:
            left_parent, right_parent = rng.choice(parent_ids, size=2, replace=False)
            breakpoint = rng.integers(1, L)
            tables.iedges.add_row(child, left_parent, child_right=breakpoint)
            tables.iedges.add_row(child, right_parent, child_left=breakpoint, child_right=L)
        parent_ids = child_ids

    tables.sort()
    return tables.graph()


gig = sim_wright_fisher_recombination(N=4, G=20, L=100, random_seed=3)
child = gig.sample_nodes(time=0)[0]
for ie in gig.iedges_for_child(child):
    print(f"Positions {ie.child_left}-{ie.child_right} of node {child.id} come from node {ie.parent}")
```

{meth}`~giglib.Graph.find_homology` finds the homology between two genomes: the segments of each
that trace back to the same segment of a common ancestor, and their most recent common ancestor
(MRCA):

```{code-cell}
u, v = gig.sample_nodes(time=0).ids[:2]
for h in gig.find_homology(u, v):
    print(f"Node {h.mrca} (time {gig.nodes[h.mrca].time:g}) is the MRCA over {h.u.left}-{h.u.right}")
```

Again, this can be converted to a tree sequence, which now has several local trees:

```{code-cell}
ts = gig.to_tree_sequence().simplify(gig.sample_nodes(time=0).ids)
print(ts.num_trees, "trees. The first one is:")
print(ts.first().draw_text())
```

Simulations that also include structural variants, such as inversions, need to place
recombination breakpoints at equivalent positions in the two parents, which is what
{meth}`~giglib.Tables.find_homology` is for. See {ref}`sec_usage_simulations` for examples
of such simulations.

(sec_examples_homology)=

## Finding homology

{meth}`~giglib.Tables.find_homology` finds which segments of two genomes descend from the same
segment of a common ancestor (see {ref}`finding homology <sec_usage_homology>`). Here is a small
GIG to try it on. An ancestor `A` has two copies of a region of an older ancestor `R` (a tandem
duplication). Genome `u` inherits both copies. Genome `v` inherits the first copy, with its second
half inverted, and only the first half of the second copy. This *inheritance plot*
({func}`~giglib.tools.viz.plot_inheritance`) draws each genome as a horizontal bar, and each iedge
as a band joining an interval of a child (below) to the interval of its parent (above) that it
inherits; a band that crosses itself is an inversion, and the bands are translucent, so where they
overlap (from the two copies in `A` to the one region of `R`), they are darker:

```{code-cell}
:tags: [hide-input]

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import giglib as gigl
from giglib.tools import viz

tables = gigl.Tables()
R = tables.nodes.add_row(10)
A = tables.nodes.add_row(5)
u = tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
v = tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
# A has two copies of R's positions 0-10
tables.iedges.add_row(A, R, child_left=0, child_right=10, parent_left=0, parent_right=10)
tables.iedges.add_row(A, R, child_left=10, child_right=20, parent_left=0, parent_right=10)
# u inherits both copies
tables.iedges.add_row(u, A, child_right=20)
# v inherits the first copy, with its second half (A's 5-10) inverted, and the first half of the second
tables.iedges.add_row(v, A, child_left=0, child_right=5, parent_left=0, parent_right=5)
tables.iedges.add_row(v, A, child_left=5, child_right=10, parent_left=10, parent_right=5)
tables.iedges.add_row(v, A, child_left=10, child_right=15, parent_left=10, parent_right=15)
tables.sort()
tables.validate()

gig = tables.copy().graph()
rows = [[R], [A], [v, u]]  # the genomes drawn, in rows from the top
genome_labels = {R: "R", A: "A", u: "u", v: "v"}
layout = viz.inheritance_layout(gig, rows)  # where each genome's bar is drawn
# A colour for each record of homology, the same in every plot (all the homology includes every record)
record_colours = dict(zip(tables.find_homology(u, v, mode="all"), plt.get_cmap("tab10").colors))


def draw(ax, records=(), title=None):
    """
    Draw the GIG, with the segments of u, v and their MRCA in each homology record coloured:
    in the top half of each genome if the MRCA is A, and in the bottom half if it is R
    """
    viz.plot_inheritance(gig, rows, labels=genome_labels, ax=ax, legend=False)
    for h in records:
        colour = record_colours[h]
        bottom = 0.15 if h.mrca == A else 0  # the top or bottom half of a genome's bar (0.3 high)
        for node, segment in [(u, h.u), (v, h.v), (h.mrca, h.mrca_segment)]:
            x, y = layout[node]
            left, right = sorted([segment.left, segment.right])
            ax.add_patch(Rectangle((x + left + 0.1, y + bottom), right - left - 0.2, 0.15, color=colour))
    if title is not None:
        ax.set_title(title, loc="left")


fig, ax = plt.subplots(figsize=(8, 3))
draw(ax)
plt.show()
```

The result is a list of {class}`~giglib.Homology` records, sorted by position in `u`. Each record
says that a segment of `u` and a segment of `v` descend from the same segment (`mrca_segment`) of
their most recent common ancestor (`mrca`):

```{code-cell}
for h in tables.find_homology(u, v):
    print(h)
```

Positions in `u` run from `u.left` to `u.right`, and correspond, in order, to positions running
from `v.left` towards `v.right` (and likewise in the MRCA). So the first record says that
positions 0 to 5 of `u` are homologous to positions 0 to 5 of `v`, through positions 0 to 5 of
`A`. In the second, `v.left` is greater than `v.right`: `v`'s segment runs backwards, because of
the inversion, so positions 5 to 10 of `u` match positions 9 down to 5 of `v`. This record is
highlighted here:

```{code-cell}
:tags: [hide-input]

fig, ax = plt.subplots(figsize=(8, 3))
draw(ax, [tables.find_homology(u, v)[1]])
plt.show()
```

Each record has some properties that make it easier to use:

```{code-cell}
h = tables.find_homology(u, v)[1]
print("Number of positions:", h.length)
print("Reversed (e.g. by an inversion):", h.is_reversed)
print("The map from u to v:", h.map)
print("Position 5 of u is homologous to position", h.map.position(5), "of v")
print("Time of the MRCA:", tables.nodes.time[h.mrca])
```

{class}`~giglib.Segment` records can be passed as keyword arguments, e.g. to get the sequence of
a segment (if the GIG has mutations) with `gig.haplotype(u, **h.u)`.

### Which homology is found

So far, there is no homology for the second half of `u`'s second copy (its positions 15 to 20).
By default (`mode="first_mrca"`), each lineage stops being traced at the first MRCA it reaches.
The lineage of `v`'s positions 5 to 10 reaches `A`, where it meets that of `u`'s positions 5 to
10, and stops. So it isn't there to meet the lineage of `u`'s positions 15 to 20, which only meets
it further back, in `R`. The other modes find more:

```{code-cell}
names = {R: "R", A: "A"}
for mode in ["first_mrca", "closest_homologues", "all"]:
    print(f"{mode}:")
    for h in tables.find_homology(u, v, mode=mode):
        mrca = names[h.mrca]
        print(f"  u {h.u.left}-{h.u.right} ~ v {h.v.left}-{h.v.right}, through {mrca} (time {tables.nodes.time[h.mrca]:g})")
```

- `"closest_homologues"` also finds that `u`'s positions 15 to 20 are homologous to `v`'s
  positions 5 to 10 (reversed), through `R`. This is the closest homology that `u`'s positions
  have, as `v` has nothing closer.
- `"all"` also finds the older homology *between the copies*: e.g. `u`'s positions 0 to 5 (in
  its first copy) are homologous to `v`'s positions 10 to 15 (its half of the second copy),
  through `R`. But both of these positions have closer homologues, through `A` (`u`'s 0 to 5
  with `v`'s 0 to 5, and `v`'s 10 to 15 with `u`'s 10 to 15), so this is *remote* homology,
  which `"closest_homologues"` leaves out.

In these inheritance plots, each record of homology is a different colour, on its segments of
`u`, `v` and their MRCA: in the top half of each genome if the MRCA is `A`, and in the bottom
half if it is `R`. (Several records can descend from the same segment of their MRCA, e.g. `R`'s
positions 0 to 5, shared by the two records of homology between the copies, so only one of their
colours shows there.)

```{code-cell}
:tags: [hide-input]

fig, axes = plt.subplots(3, 1, figsize=(8, 9))
for ax, mode in zip(axes, ["first_mrca", "closest_homologues", "all"]):
    draw(ax, tables.find_homology(u, v, mode=mode), title=f'mode="{mode}"')
plt.show()
```

The homology between two genomes is easiest to see in a homology plot (akin to a dot plot, but of
homology by descent rather than sequence similarity: see {ref}`the homology tools
<sec_tools_homology>`), coloured by the time of the MRCA. This one shows all the homology:

```{code-cell}
from giglib.tools import viz

ax = viz.plot_homology(tables.copy().graph(), u, v)
ax.set_xlabel("position in u")
ax.set_ylabel("position in v")
plt.show()
```

(sec_examples_gigs)=

## Ready-made example GIGs

The `giglib.examples` module has small GIGs taken from real loci, for trying out methods, and as
worked examples of how a GIG represents a rearranged genome. Import it explicitly (`import
giglib.examples`). Each one says where it comes from, and which parts of it are a reconstruction.

```{eval-rst}
.. automodule:: giglib.examples
  :members:
```

(sec_examples_gigs_amylase)=

### The human amylase locus

{func}`~giglib.examples.amylase` is a simplified version of the structural haplotypes of the
human amylase locus described by {cite:t}`bolognini2024amylase`. The ancestral haplotype
(H1<sup>a</sup>, as in other great apes, Neanderthals and Denisovans) has one copy each of the
genes AMY2B, AMY2A and AMY1, in units of segmental duplications between two unique flanks. The
derived structures repeat these units, in either orientation, and are named `HxAyBz` for x copies
of AMY1, y of AMY2A and z of AMY2B.

A GIG records each haplotype as *inheritance* of the ancestral units, so a duplication is two
iedges from one interval of an ancestor, and an inverted copy is an iedge whose parent interval
runs backwards. Drawing the genomes one above another gives a picture much like Fig. 2c of the
paper, with each gene in its own colour, and chevrons showing the direction of each copy:

```{code-cell}
import matplotlib.pyplot as plt

import giglib.examples
from giglib.tools import annotations, viz

gig = giglib.examples.amylase()
genes = annotations.anchored(gig, "genes")
colours = {"AMY1": "tab:red", "AMY2A": "tab:orange", "AMY2B": "tab:purple"}
samples = sorted(gig.sample_nodes(time=0).ids, key=lambda u: gig.sequence_length(int(u)))

# Each genome's copies of each gene, as intervals (reversed if the copy is reversed)
found = annotations.descent(gig, genes, nodes=[int(u) for u in samples])
features = {}
for u in samples:
    kinds = {}
    for gene, pieces in zip(genes, found[int(u)]):
        starts, ends = [], []
        for piece in pieces:
            left, right = piece.segment.left, piece.segment.right
            starts.append(right if piece.to_node.sign < 0 else left)  # (reversed: end before start)
            ends.append(left if piece.to_node.sign < 0 else right)
        if starts:
            kinds[gene.info["name"]] = (starts, ends)
    features[int(u)] = kinds



def draw_haplotypes(arrows=()):
    longest = max(gig.sequence_length(int(u)) for u in samples)
    fig, axes = plt.subplots(len(samples), 1, figsize=(9, 0.5 * len(samples)), sharex=True)
    for i, (u, ax) in enumerate(zip(samples, axes)):
        viz.plot_genome(
            gig.sequence_length(int(u)),
            features[int(u)],
            right=longest,
            ax=ax,
            colours=colours,
            arrows=arrows,
            legend=i == 0,
            xaxis=i == len(samples) - 1,
        )
        ax.set_ylabel(gig.nodes[u].metadata["structure"], rotation=0, ha="right", va="center")
    plt.show()


draw_haplotypes()
```

The genes can also be drawn as arrows (with `arrows=`), as in the paper's figure, which shows the
direction of each copy at a glance:

```{code-cell}
draw_haplotypes(arrows=list(colours))
```

Because the copies are recorded as inheritance, the copy number of each gene in each haplotype is
found from the GIG itself, rather than being stored: the genes are {ref}`anchored features
<sec_tools_annotations>` of the ancestral genome, and
{func}`~giglib.tools.annotations.descent` finds every copy, whole or partial, in every genome:

```{code-cell}
for u in samples:
    counts = {
        gene.info["name"]: sum(
            piece.segment.right - piece.segment.left == gene.right - gene.left for piece in pieces
        )
        for gene, pieces in zip(genes, found[int(u)])
    }
    print(f"{gig.nodes[u].metadata['structure']:>7}: {counts}")
```

The counts match each structure's name, including the partial copies of AMY2A (the pseudogene
AMY2A<sup>p</sup>), which aren't counted as copies of the gene: H2A0 has none, though it has
material from the AMY2A unit.
