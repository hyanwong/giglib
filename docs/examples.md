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
paper, with each gene in its own colour, and chevrons showing the direction of each copy. On the
left is the genealogy of the left flank, which is unique sequence, so it lines up in every genome:
it is picked out with {meth}`~giglib.Graph.keep_intervals` and {meth}`~giglib.Graph.trim`, and
converted to a tree sequence. It is the example's simplified version of the paper's genealogy of
the flank (its Fig. 3c). The tree in Fig. 2c is different: it is not a genealogy, but joins
similar structures (a neighbour-joining tree of the distances between them). Some branches of the
tree here are rotated to keep the genomes roughly in the order of Fig. 2c, but genomes with similar
structures need not be close relatives, so the order can't match exactly.

```{code-cell}
import matplotlib.pyplot as plt

import giglib.examples
from giglib.tools import annotations, viz

gig = giglib.examples.amylase()
genes = annotations.anchored(gig, "genes")
colours = {"AMY1": "tab:red", "AMY2A": "tab:orange", "AMY2B": "tab:purple"}
samples = [int(u) for u in gig.sample_nodes(time=0).ids]

# The tree of the left flank, which is unique sequence, so lines up in every genome: kept with
# keep_intervals(), trimmed, and converted to a tree sequence (whose samples 0, 1, 2, ... are
# the genomes in the order given)
flank = gig.keep_intervals(samples[0], [(0, 100_000)]).trim()
tree = flank.to_tree_sequence(infinite_time=1000).simplify(samples).first()

# The leaves from the top, with branches rotated to keep close to the order of Fig. 2c: at each
# node, the child whose genomes come first there is drawn first
fig_2c = ["H5", "H4A2", "H3r", "H2A2B2", "H3A3B3", "H4A2B2", "H7", "H9", "H2A0", "H1a"]


def rank(u):
    return min(fig_2c.index(gig.nodes[samples[leaf]].metadata["structure"]) for leaf in tree.leaves(u))


def leaves_in_order(u):
    if tree.is_leaf(u):
        return [u]
    return [leaf for c in sorted(tree.children(u), key=rank) for leaf in leaves_in_order(c)]


leaves = leaves_in_order(tree.root)
samples = [samples[leaf] for leaf in leaves]



def copies(anchors):
    """
    Each genome's copies of each anchored feature, as intervals (from end to start if the copy
    is reversed), for plotting
    """
    found = annotations.descent(gig, anchors, nodes=samples)
    result = {}
    for u in samples:
        kinds = {}
        for anchor, pieces in zip(anchors, found[u]):
            starts, ends = [], []
            for piece in pieces:
                left, right = piece.segment.left, piece.segment.right
                starts.append(right if piece.to_node.sign < 0 else left)
                ends.append(left if piece.to_node.sign < 0 else right)
            if starts:
                kinds[anchor.info["name"]] = (starts, ends)
        result[u] = kinds
    return result


features = copies(genes)


def draw_tree(ax, tree):
    # The tree on its side, with a leaf for each row (from the top) and time running leftwards
    y = {leaf: i for i, leaf in enumerate(leaves)}
    for u in tree.nodes(order="postorder"):
        if tree.is_internal(u):
            children = [y[c] for c in tree.children(u)]
            y[u] = sum(children) / len(children)
            ax.plot([tree.time(u)] * 2, [min(children), max(children)], color="0.3")
        if tree.parent(u) != -1:
            ax.plot([tree.time(u), tree.time(tree.parent(u))], [y[u], y[u]], color="0.3")
    ax.set_ylim(tree.num_samples() - 0.5, -0.5)
    ax.invert_xaxis()
    ax.set_xlabel("kyr BP")
    ax.set_yticks([])
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)


def tree_and_axes(width_ratio):
    """A figure with the tree on the left, and an axes for each genome beside it"""
    fig = plt.figure(figsize=(12, 0.55 * len(samples)))
    grid = fig.add_gridspec(len(samples), 2, width_ratios=[1, width_ratio], hspace=0, wspace=0.03)
    draw_tree(fig.add_subplot(grid[:, 0]), tree)
    return [fig.add_subplot(grid[i, 1]) for i in range(len(samples))]


longest = max(gig.sequence_length(u) for u in samples)
for i, (u, ax) in enumerate(zip(samples, tree_and_axes(4))):
    viz.plot_genome(
        gig.sequence_length(u),
        features[u],
        right=longest * 1.12,  # (with room for the label)
        ax=ax,
        colours=colours,
        legend=i == 0,
        xaxis=i == len(samples) - 1,
    )
    ax.text(gig.sequence_length(u) + longest * 0.01, 0.5, gig.nodes[u].metadata["structure"], va="center")
plt.show()
```

The paper draws each *unit* of the locus (the segmental duplications, and the flanks) as an arrow
in its own colour, with the genes labelled above them. The units are recorded as anchored
features too, so their copies are found in the same way, and drawn with `arrows=`:

```{code-cell}
units = annotations.anchored(gig, "amylase_units")
unit_features = copies(units)
# Colours close to those of the paper's figure
unit_colours = {
    "left flank": "0.8",
    "AMY2B unit": "#f0a050",
    "link": "#4a7fb5",
    "spacer": "#f5dc82",
    "AMY2A unit": "#9ed69a",
    "AMY1 unit": "#d9403a",
    "right flank": "0.35",
}
gene_labels = {"AMY1": ("1", "#c0302a"), "AMY2A": ("2A", "#2e8b2e"), "AMY2B": ("2B", "#e07b20")}
gene_lengths = {gene.info["name"]: gene.right - gene.left for gene in genes}

for i, (u, ax) in enumerate(zip(samples, tree_and_axes(5))):
    viz.plot_genome(
        gig.sequence_length(u),
        unit_features[u],
        right=longest * 1.12,
        ax=ax,
        colours=unit_colours,
        arrows=list(unit_colours),
        outline=list(unit_colours),
        legend=False,
        xaxis=i == len(samples) - 1,
    )
    ax.set_frame_on(False)
    # Each copy of a gene labelled above it, with its direction ("p" for a partial copy)
    for gene, (starts, ends) in features[u].items():
        label, colour = gene_labels[gene]
        for start, end in zip(starts, ends):
            partial = abs(end - start) < gene_lengths[gene]
            text = label + ("p" if partial else "") + ("\u2192" if end > start else "\u2190")
            ax.text((start + end) / 2, 0.8, text, ha="center", va="bottom", fontsize=7, color=colour)
    ax.text(gig.sequence_length(u) + longest * 0.01, 0.5, gig.nodes[u].metadata["structure"], va="center")
plt.show()
```

Because the copies are recorded as inheritance, the copy number of each gene in each haplotype is
found from the GIG itself, rather than being stored: the genes are {ref}`anchored features
<sec_tools_annotations>` of the ancestral genome, and
{func}`~giglib.tools.annotations.descent` finds every copy, whole or partial, in every genome:

```{code-cell}
found = annotations.descent(gig, genes, nodes=samples)
for u in samples:
    counts = {}
    for gene, pieces in zip(genes, found[u]):
        name = gene.info["name"]
        for piece in pieces:
            whole = piece.segment.right - piece.segment.left == gene.right - gene.left
            kind = name if whole else name + "p"  # (a partial copy, e.g. the pseudogene AMY2Ap)
            counts[kind] = counts.get(kind, 0) + 1
    print(f"{gig.nodes[u].metadata['structure']:>7}: {counts}")
```

The counts of whole copies match each structure's name. The partial copies of AMY2A (the
pseudogene AMY2A<sup>p</sup>) are found too, from the same anchored gene, without recording them
separately: H2A0 has no copy of AMY2A, but has one of AMY2A<sup>p</sup>, so material from the
AMY2A unit.
