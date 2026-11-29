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

(sec_design_homology_index)=

# The homology index

**Status: Proposed.** Not implemented. Measurements show that it is needed for large simulations:
finding homology by tracing grows with the depth of the graph, and would dominate (see
{ref}`sec_design_storage_target`). Discussion: {issue}`140` (which also covers {issue}`210`).
Related: {ref}`sec_design_simplification` (the operation that would build it),
{ref}`sec_design_homology`, {ref}`sec_design_recombination`, {ref}`sec_design_storage` (cached
indexes), {ref}`sec_design_mutations` (reference sequences).

## Purpose

Many questions about homology don't need to know *when* two positions shared an ancestor, only
*which* positions are homologous, and in which orientation. Two examples are choosing where a
crossover goes, and finding homology blocks ({func}`giglib.tools.homology.homology_blocks`, which
the microsatellite simulator calls at every meiosis). At the moment they trace both genomes up
through the graph, at a cost that grows with its depth and with how fragmented it is.

The *homology index* would answer them faster. It is a set of iedges that map each genome
directly up to a few kept ancestors, by composing the iedges in between, as
{meth}`~giglib.Tables.simplify` does (see {ref}`sec_design_simplification`). This **merges changes
across generations**. For example, a microsatellite that expanded, contracted and expanded again
becomes a single net shift, or none at all if it returned to its ancestral length. So the number of
pieces in a genome's map depends on how many places it differs from its kept ancestors, not on how
many generations lie between them. It **can't merge differences between individuals**. The map
from `u` to `v` has a piece boundary wherever the two genomes differ in length, as that is a real
difference between them. Chaining blocks is still what decides which homology is allelic.

## An internal cache, not data

In storage terms, the index is just **another table**: an internal {class}`~giglib.tables.IEdgeTable`,
maintained by the {class}`~giglib.Tables` alongside the iedges, whose rows map each genome to its
nearest kept ancestors (with the same columns as the iedges, in the original node IDs, and no node
rows, metadata or mutations of its own). But it is derived entirely from the iedges, so it is a
**cache**, like the indexes of the iedges above and below each node:

- it is owned by the tables, never saved, and rebuilt or updated when needed;
- it is invalidated when the iedges change (e.g. by a version counter, as the node table's version
  already invalidates the node-time validity flags);
- it must never change an answer, only how quickly it is found;
- its public face is the queries that use it (e.g. `homologous_location()`, placing crossovers,
  {func}`~giglib.tools.homology.homology_blocks`, {meth}`~giglib.Graph.ancestral_allele_at`), not
  the index itself.

It stays reference-free: its tops are whichever nodes are kept, not a chosen reference genome.
That is the difference from the **reference mapping** proposed in the mutations design
({ref}`sec_design_mutations`), which maps nodes onto shared reference sequences to give ancestral
states. That mapping is data, with a meaning of its own, which users see and save. The two can
share the format of their rows (an interval of a node, an interval of its target, and an
orientation) and the code that composes maps, but not their status.

## Which nodes to keep

The index composes iedges, as {meth}`~giglib.Tables.simplify` does, but with a different rule for
which nodes to keep, and is built from the oldest node down (see
{ref}`sec_design_homology_index_building`). Simplification keeps every branch point
of the position tree, of two kinds (see {ref}`sec_design_simplification_branch_points`):
*splits*, where lineages from different children merge, and *copies*, where two iedges of one child
inherit the same position (the parent of a duplication). There is a range of options:

| Keeps | Can tell allelic from paralogous? | Pieces per genome |
|---|---|---|
| Only the roots: maps to the roots ({issue}`210`) | No | Fewest |
| Duplication nodes (and the ends of lineages); bypasses splits and copies | Yes | One per region, plus about one per breakpoint of a structural variant in the genome's ancestry |
| Splits and copies: simplification itself | Yes (and gives MRCAs) | Many, as each lineage passes through every coalescence |

**Maps to the roots** are enough to find homology blocks, which depend only on *where* positions
map to. But they find homology of every age. If everything descends from one ancestral position,
every copy of a repeat maps to the same root position. Then allelic and paralogous pairs can't be
told apart, which is what choosing a crossover needs.

**Keeping duplication nodes** fixes this. The duplication node D of two copies (the oldest genome
with both, see {ref}`sec_design_simplification_branch_points`) holds them at distinct positions.
So copy 1 in `u` and copy 1 in `v` reach the same position of D (allelic), while copy 1 in `u` and
copy 2 in `v` reach different positions of D (paralogous). The parent of the duplication P, where
the copies merge, needn't be kept: above D, both copies map to the same position of D's own kept
ancestor, as they do of P. Inversions and deletions need no kept nodes, as they just change the
map, or remove positions. This is the suggested rule: keep the duplication nodes, each in its
duplicated region, and the ends of lineages (roots, and positions with no parent), and bypass
everything else, splits and copies alike.

**Duplication nodes are found from the graph, not from flags.** The duplication node of two copies
is the oldest node whose genome contains both (see {ref}`sec_design_simplification`). A simulator
could flag the duplication nodes it creates, but simplification changes which node that is, in both
directions, so flags would become wrong:

- If the duplication node is not a branch point (it has one descendant lineage), simplification
  bypasses it, and the kept node below it then has two iedges to the parent of the duplication,
  composed through it. That node is now the oldest kept genome with both copies, but has no flag.
- If no sample inherits both copies (e.g. one was later lost in every lineage leading to a sample),
  the flagged node no longer holds a duplication of anything ancestral to the samples.

So a duplication node is defined, and found, by the structure of the graph, which simplification
preserves (composing iedges keeps two copies of a position as two copies): it is a node whose map to
its kept ancestors isn't one-to-one, i.e. with two positions that map to the same position of a kept
ancestor. A tandem duplication shows in the node's own iedges, as two whose parent intervals
overlap in the same parent. A duplication by unequal crossing-over doesn't, as the copies come from
different parents, and only show as the same ancestral position once the maps of the parents are
known: so duplication nodes are found while building the index from the oldest node down (see
{ref}`sec_design_homology_index_building`).

### How a query works, and what it needs

To find whether position `x` of `u` and position `y` of `v` are the same copy, without their MRCA:

1. **Each genome maps to its nearest kept ancestor,** region by region, by composing the iedges
   through everything in between (splits, and nodes with a single lineage).
2. **Kept ancestors map up in turn,** to theirs, so the index is a forest of maps between kept
   nodes (like a heavily simplified graph), not a single map to the roots.
3. **Lift `x` and `y` up their chains of kept ancestors, to the first that they share.** If they
   reach the same position of it, they are the same copy; if different positions, they are
   different copies of a duplication at that node; if they share no kept ancestor, they aren't
   homologous.

This is why **duplication nodes are kept even where they are splits.** If D has two descendants
that each inherit both copies, D is also a split. If the index bypassed it there, the first kept
ancestor shared by copy 1 in one descendant and copy 2 in the other would be above P, where they
reach the same position, so paralogous pairs would look allelic. As the kept ancestor of its
duplicated region, D is kept there whether or not lineages also merge at it.

(sec_design_homology_index_building)=

### Building the index: from the oldest node down

The index is built by visiting the nodes from the oldest to the youngest (for example, of tables
that have already been simplified):

1. A root, or a sample, is kept. Its map is to itself (a root) or to its kept ancestors.
2. Any other node's map to the kept ancestors is its iedges composed with its parents' maps, which
   are already known, as its parents are older.
3. If that map isn't one-to-one, the node is a duplication node: it is kept, as the kept ancestor
   of the positions with the same ancestral position (and the rest of its map stays as it is).
4. Otherwise the node is bypassed, and its children use its map.

**Both directions.** This gives each genome's forward map: its own positions to positions of its
kept ancestors, which is what lifting a position needs. Finding the homologues of a position also
needs the reverse: which positions of the other genome reach a given position of a kept ancestor.
That needs no more pieces, only the same pieces in a second order, by their position in the
ancestor (as an index of iedges by parent does): a binary search of `v`'s pieces by ancestral
position, or, where `v` reaches the ancestor through other kept nodes, one such search for each
step down `v`'s chain. Both orders are built, and kept up to date, together.

**Lookups take one search per step, so chains are kept, not flattened.** A lookup walks up each
genome's chain of kept ancestors to the first they share, with a binary search at each step, so it
costs about (steps) × log(pieces), not a single search. Flattening each genome's map to every
kept ancestor on its chain would make any shared ancestor a single search away, but at a large cost
in storage, as composing through every level brings back the fragmentation that kept nodes share:
in the single-origin simulation with crossovers below (60 genomes), the samples alone would need
about 800 to 960 pieces each, against about 10 per kept node with chains, 50 to 90 times as many.

**Intervals are looked up whole.** The homologues of a window (e.g. around a candidate crossover)
are found by lifting the window piece by piece, splitting it only at the boundaries of the pieces it
crosses, rather than position by position, and likewise down the other genome's chain.

This is the same as keeping the index up to date in a forward simulation, where each child's map
is composed from its parents' as it is born (see below), so one routine can do both. It can't be
done by the simplify core, which visits nodes from the samples up: a node's map to its kept
ancestors isn't known when the node is visited, so the core can only see duplications in a node's
own iedges (tandem ones), not those made by unequal crossing-over. An attempt that way ({pr}`278`)
missed 13 of the 34 duplication nodes in a single-origin simulation with crossovers, whose
bypassing pushed their maps into every genome below them (see
{ref}`sec_design_homology_index_fragmentation`).

Where `u` has more copies of a region than `v` (e.g. a duplication in `u`'s lineage only), each of
`u`'s copies lifts to the same position as `v`'s, so all are reported as homologous to it (see
below).

**Checked on simulations:** without recombination, there is an exact reference, found by tracing
both positions up until their lineages meet: they are the same copy if they arrive from different
children (a split), and different copies if through two iedges of one child (a copy). With
duplication nodes found as children are born (as below), the index's answer agreed with the
reference for all 20,081 pairs of positions compared (between and within 8 genomes of each of 4
simulations from a single base, 20 genomes over 120 generations, with tandem duplications and
deletions): 1,210 the same copy, 18,871 different copies. With recombination there is no such
reference, as copies made by unequal crossing-over meet at an ordinary split.

## Several homologous positions

A position can have more than one homologous position in the other genome (e.g. after a tandem
duplication), or none (after a deletion). Queries return **all of them**, as the most general
answer: choosing one (e.g. at random, to place a crossover) can be built on that, and so can
reporting the ambiguity.

## What it can't answer

With the splits bypassed, the index doesn't give the MRCA or the TMRCA of allelic pairs. So it
can't serve {meth}`~giglib.Tables.find_homology`, which reports them. Queries that need times use
the iedges (after simplifying, which is the right speed-up for them: see the findings in
`evaluation/README.md`). Mutations are unaffected: they stay above their nodes in the real graph.

**Two levels.** Queries that need times can still use the index first: it finds the candidate
homologous regions (e.g. the copies of a window in the other genome), and the graph is consulted
only for those, to find their MRCAs, or to rank them by how recent their common ancestor is. That
would suit rules that depend on divergence, such as crossover rates that depend on the TMRCA, or
gene conversion between the closest copies (see {ref}`sec_design_recombination`).

## When it helps

A query traces each lineage through every kept node, in each region (local tree) of the genome.
After simplifying, the cost for a pair of genomes is roughly (nodes on a lineage in a local tree,
about 2 ln *n* for *n* samples in a coalescent) × (number of local trees). With the index, a genome
costs its number of pieces. So the gain is large for **many samples, with recombination, and few
structural variants**: the human-like case. But with recombination *and* structural variants, the
number of pieces can grow so much that the index is slower, as below.

(sec_design_homology_index_fragmentation)=

### Fragmentation: what bypassing coalescences costs

Bypassing a node moves its map into every genome below it. Suppose a coalescence node C has `k`
descendant genomes, and C's own map to the root is in `b` pieces, e.g. because C is a recombinant,
joining lineages with different histories of indels, so that its pieces map to the root with
different shifts. Simplifying keeps C, so the `k` genomes each have one iedge to C, and C has its
`b` pieces: `k + b` iedges, the fragmentation stored once and shared. The index bypasses C, so
each of the `k` genomes maps to the root in `b` pieces: `k × b` iedges.

In this example, C joins a lineage with a deletion of the root's positions 20-30 to one without
it, so its positions map to the root in three pieces (the middle one shifted by the deletion), and
five samples copy all of C
(show the code to see how). Each bar is a genome, cut into its iedges, coloured by where they map
to:

```{code-cell}
:tags: [hide-input]

import matplotlib.pyplot as plt

import giglib as gigl


def fragmentation_example(num_samples=5):
    # A root R (100 positions). A1 inherits R with a deletion of R's 20-30; A2 copies R.
    # C, a recombinant, inherits A1's 0-50 and A2's 50-90, so C's positions map to R with
    # different shifts (0-20 to 0-20, 20-50 to 30-60, and 50-90 to 50-90). Then each sample
    # copies all of C.
    tables = gigl.Tables()
    R = tables.nodes.add_row(3)
    A1 = tables.nodes.add_row(2)
    A2 = tables.nodes.add_row(2)
    C = tables.nodes.add_row(1)
    tables.iedges.add_row(A1, R, child_left=0, child_right=20, parent_left=0, parent_right=20)
    tables.iedges.add_row(A1, R, child_left=20, child_right=90, parent_left=30, parent_right=100)
    tables.iedges.add_row(A2, R, child_right=100)
    tables.iedges.add_row(C, A1, child_left=0, child_right=50, parent_left=0, parent_right=50)
    tables.iedges.add_row(C, A2, child_left=50, child_right=90, parent_left=50, parent_right=90)
    samples = []
    for _ in range(num_samples):
        sample = tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
        tables.iedges.add_row(sample, C, child_right=90)
        samples.append(sample)
    tables.sort()
    tables.validate()
    return tables, samples


def bars(ax, title, pieces, names):
    # Draw each genome as a bar of its pieces, (child, left, right, parent, parent_left),
    # coloured by what they map to
    children = sorted({child for child, *_ in pieces}, key=lambda u: (names[u] != "C", u))
    for row, child in enumerate(reversed(children)):
        for c, left, right, parent, parent_left in pieces:
            if c == child:
                shift = parent_left - left
                label = "maps to C" if names[parent] == "C" else f"maps to R, shift {shift:+d}"
                colour = colours.setdefault(label, f"C{len(colours) - 1}")
                ax.barh(row, right - left, left=left, color=colour, edgecolor="white")
    ax.set_yticks(range(len(children)), [names[c] for c in reversed(children)])
    ax.set_xlabel("position in the genome")
    ax.set_title(f"{title}: {len(pieces)} iedges")


tables, samples = fragmentation_example()
tables.simplify(samples)  # keeps C, as a coalescence
names = {u: {3: "R", 1: "C"}.get(node.time, f"sample {u}") for u, node in enumerate(tables.nodes)}
simplified = [(ie.child, ie.child_left, ie.child_right, ie.parent, ie.parent_left) for ie in tables.iedges]
# Bypassing C: each sample (which copies all of C) maps straight to R, through C's pieces
(C,) = [u for u, name in names.items() if name == "C"]
pieces_of_C = [(left, right, parent, parent_left) for child, left, right, parent, parent_left in simplified if child == C]
bypassed = [(child, *piece) for child, *_ in simplified if child != C for piece in pieces_of_C]

colours = {"maps to C": "lightgrey"}
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
bars(axes[0], "simplified (keeping C)", simplified, names)
bars(axes[1], "bypassing C", bypassed, names)
handles = [plt.Rectangle((0, 0), 1, 1, color=colour) for colour in colours.values()]
fig.legend(handles, colours.keys(), loc="center right")
plt.tight_layout(rect=(0, 0, 0.83, 1))
plt.show()
```

In simulations, the effect is real but modest, once duplication nodes are all found. These were
measured by building the index from the oldest node down, as above, on simplified tables, with
direct lookups of windows (each position lifted through its genome's pieces by bisection, and
matched against the other genome's positions arranged by their ancestral positions, prepared once
per genome), and the homologous pairs were checked against `mode="all"`:

| Single-origin simulator with crossovers (60 genomes, 300 generations) | Pieces in all | Steps per lookup | Per window of 50 |
|---|---|---|---|
| Simplified (every coalescence kept) | 996 | 16.4 | 0.19 ms |
| Homology index (no coalescences kept) | 1,035 | 9.0 | 0.11 ms |
| Shared maps (coalescences kept where they save pieces, see below) | 651 | 10.6 | 0.13 ms |

After 100 generations the numbers were similar (825, 837 and 526 pieces). Without structural
variants there is no fragmentation: in a Wright-Fisher simulation with crossovers (100 genomes,
180 generations), every position maps to the single root at the same coordinates, so each genome is
a single piece, and a lookup a single step (0.08 ms per window of 200, against 0.51 ms through the
simplified graph, which grows with depth).

(An earlier measurement with {pr}`278`, which found only tandem duplication nodes, gave about 100
pieces per genome, and whole-genome queries 4 to 5 times slower than after simplifying: most of
that fragmentation came from the duplication nodes it missed.)

So the index trades depth for width, but in these simulations at little cost. Two things help:

- **Look up positions, not whole genomes.** Finding the homologues of one position, or of a small
  window (as placing crossovers by sampling needs, see {ref}`sec_design_recombination_sampling`),
  is a binary search over a genome's pieces at each step. Tracing through the index instead (as
  {meth}`~giglib.Tables.find_homology` would) traces the whole of the other genome.
- **Share maps.** As node times don't matter, a node can be kept purely to share its map: keeping C
  costs `k + b` pieces instead of `k × b`. So, when building the index from the oldest node down, a
  node that is bypassed by the rule above can instead be kept if bypassing it would give more
  pieces in all than keeping it. In the simulation above, this cut the pieces by about a third, for
  about one more step per lookup, and kept nothing extra without structural variants.

## Keeping it up to date

In a forward simulation, a child's map is its parents' maps composed through the child's iedges.
That is proportional to the number of pieces, with no tracing. Adjacent pieces with the same top
and a continuous map merge (as {meth}`~giglib.tables.IEdgeTable.squash` does), so without
structural variants a genome stays at about one piece per region.

**Sharing at birth.** If copying a parent's pieces into each child turns out to be expensive, a child
can instead refer to its parent, keeping the parent as a node whose map it shares: the sharing of
maps above, applied as genomes are born. (This gives the benefit of persistent interval maps, which
share structure between versions, without a separate structure: in the index, a kept node *is* the
shared part.)

**New duplication nodes are found as children are born,** whichever way the copies arose. If two
positions of the child map to the same position of a top, but no position of either parent does so
(for those positions), the child is the oldest genome with both copies: a new duplication node.
It then becomes the top of the duplicated region for its descendants, so every genome's map to
its tops stays one-to-one. This covers unequal crossing-over as well as tandem duplications,
without tracking pairs of copies.

**Copies are counted relative to the duplication nodes already found.** Taken literally, "the
oldest genome containing both copies" would make any crossover child a duplication node if its
parents already carry paralogues: a child that inherits copy 1 from one parent and copy 2 from the
other is the oldest genome containing *those two lineages*, though no copy was gained. Positions
that map to different positions of a top (copy 1 and copy 2 of a duplication node) are distinct
copies, so this rule doesn't count them; only a child with two positions mapping to the *same*
position of a top has gained a copy.

These claims were checked on simulations from a single base (30 genomes over 150 generations,
with tandem duplications, deletions and crossovers, keeping the full history, 3 seeds). The rule
above found all 214 to 267 tandem duplication nodes, and 0 to 8 from unequal crossing-over, and
every genome's map stayed one-to-one; the literal reading found 499 to 1,042, counting most
crossover children. After simplifying, all but 3 or 4 of the original duplication nodes were
removed, and 2 to 7 other nodes had become duplication nodes (by the structure of their iedges),
each a descendant of a removed duplication node with the same parent, as described above. The
1 or 2 original duplication nodes that were kept but were no longer duplication nodes no longer
held both copies: none of their positions met at the parent of their duplication.

**Defragmentation.** Over a long simulation, a genome's map collects the breakpoints of every
structural variant since its tops, even those now fixed in the population (e.g. once a deletion is
fixed, the pieces either side could be one). Re-rooting at a more recent node, once all the
lineages pass through it, merges them. This is equivalent to rebuilding the index from the oldest
node down. It is only needed for speed, not for correctness, so it can be done whenever the
graph is simplified. It doesn't help with the fragmentation from recombination described in
{ref}`sec_design_homology_index_fragmentation`, whose breakpoints aren't fixed: each genome has its
own mosaic of ancestry.

## Evaluation and checks

Measure first. The `microsatellites_population_size` case in `evaluation/performance.py` (the time
per generation of a simulation that finds homology at every meiosis, as the population grows)
shows whether tracing is the bottleneck. Then measure:

- the time to find homologous locations, and homology blocks, with and without the index, against
  the population size and the depth of the graph;
- the cost of keeping the index up to date, per generation, and its size compared with the iedges;
- the cost and benefit of defragmenting, and how often to do it.

Checks of correctness, which complement each other:

- **The same homology:** the homologous pairs of positions, and their orientations, found with the
  table equal those from {meth}`~giglib.Tables.find_homology` with `mode="all"` on the full
  iedges (ignoring the MRCAs), on the graphs used to test {meth}`~giglib.Tables.simplify`
  (`tests/test_simplify.py`). Each position has a single lineage, so two positions either share
  an ancestral position or don't, and an index built from the same iedges must agree exactly. But
  where everything descends from one position (e.g. the single-origin simulator), every pair is
  homologous, so this check is trivial there.
- **The same copies:** without recombination, whether two positions are the same copy agrees
  with the reference found by tracing their lineages until they meet (see "How a query works").

Both were checked with a simple emulation of the index (built as children are born, from the
full iedges): the homologous pairs agreed exactly with `mode="all"` for 10 sets of random tables
with duplications, crossovers and several roots, and 3 microsatellite simulations (about 9,800
pairs), and the copies as described above.

## Suggested order

1. Measure, as above. Done: in the scaling cases (see {ref}`sec_design_storage_target`), checking a
   crossover against the parents' homology costs about 300 µs per meiosis, whatever the population
   size, but grows with the depth of the graph (265 µs at 20 generations deep, 1,220 µs at 180).
2. Build the index from a set of tables, from the oldest node down (see
   {ref}`sec_design_homology_index_building`), optionally sharing maps, and check it with the two
   checks above. (Tried as an experiment, in Python, outside the library: see
   {ref}`sec_design_homology_index_fragmentation`.)
3. Look up the homologues of positions and windows directly (lifting intervals piece by piece
   through the forward pieces, and searching the other genome's pieces in the reverse order), and
   measure against tracing. Then, if needed, two-level queries, consulting the graph for the MRCAs
   of the candidates.
4. Keep it up to date in a simulator (finding new duplication nodes as children are born, with the
   same routine as step 2), and use it to place crossovers by sampling.

## Open questions

- **Sharing maps:** is the extra step per lookup worth the smaller index, and should a node be kept
  only if it saves more than a few pieces?
- **A global reverse index,** from each ancestral position to the positions of *all* genomes that
  reach it: only needed for questions such as "which genomes have a homologue of this position?",
  as queries between two given genomes only need each genome's pieces in both orders.

- **Where it lives in memory,** and how it is shared between a {class}`~giglib.Tables` and the
  {class}`~giglib.Graph` views of it (the same question as for the other indexes, see
  {ref}`sec_design_storage`).
