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

(sec_design_finding_homology)=

# Finding homology quickly

**Status: Proposed**, except searching from a guess and blocks from the spans of lineages, which
are **Implemented** ({meth}`~giglib.Tables.find_homology_block` and {meth}`~giglib.Tables.lineage`,
after a prototype in {pr}`305`). Ideas for finding what is homologous to a position or window of one
genome without tracing the whole of another, gathered here so that they can be compared, by
experiment, at chromosome scale. How crossovers are placed with them is in the
{ref}`recombination note <sec_design_recombination_stabbing>`. Related: {issue}`102` (placing crossovers by sampling), {issue}`140` (the
homology index), {issue}`294` (realistic, chromosome-scale simulations),
{ref}`sec_design_homology`, {ref}`sec_design_recombination_sampling`,
{ref}`sec_design_homology_index`, {ref}`sec_design_performance`.

## Summary

- **The question** is usually local: "what in `v` is homologous to position `x` (or a window around
  it) of `u`?", e.g. to test a proposed crossover, or to find where a feature of one genome is in
  another (see {ref}`sec_design_finding_homology_uses`). But {meth}`~giglib.Tables.find_homology` traces the
  whole of `v`, as which of its positions are homologous to `x` isn't known in advance, so its cost
  grows with the length of `v` (and the depth of the graph), however small the question.
- **Allelic homology is easy to see:** in a {func}`homology plot <giglib.tools.viz.plot_homology>`
  it is the collinear backbone, a line near the diagonal, continuous except at indels and
  rearrangements. So where to look in `v`
  can usually be guessed, and the guess checked and corrected, locally.
- **A single position is cheap to trace up,** as each position has one parent: its lineage is a
  path, one step per ancestor. Two such paths, one from `u` and one from a guess in `v`, show how
  far the guess is from a homologue, in the coordinates of an ancestor they share.
- **The approaches below differ in how local they are, and what they cost to keep up:** from no
  upkeep (searching from a guess) to a map for every genome, updated at every birth (the homology
  index).

## The approaches

| Approach | Local in `u` | Local in `v` | Upkeep | Finds |
|---|---|---|---|---|
| Tracing everything ({meth}`~giglib.Tables.find_homology`) | no | no | none | all the homology (by mode) |
| Tracing a window of `u` ({pr}`271`), e.g. when sampling crossovers | yes | no | none | the closest homologues of the window |
| Searching from a guess, in both genomes (below) | yes | yes | none | a block of homology near the guess |
| Caching traced lineages (below) | yes | yes | none: built where queries are made | a homologue near the guess |
| Landmarks (see {ref}`sec_design_homology_index_simulations`) | yes | yes | a few positions per genome, at birth | a window of `v`, then traced |
| The homology index ({ref}`sec_design_homology_index`) | yes | yes | a map per genome, at birth | all homologues, by lookup |

(sec_design_finding_homology_uses)=

## Uses

Searching from a guess is a general way to locate a position of one genome in another. So far it
has two uses:

- **Placing crossovers:** a proposed break of `u` is located in `v`, and the chain of homology
  through it is walked, to test whether a crossover is allowed there
  ({func}`~giglib.tools.recombination.sample_crossover`; see
  {ref}`sec_design_recombination_stabbing`).
- **Finding features on demand:** a feature's position in an anchor genome (e.g. a microsatellite
  in a founder) is located in another genome, using the position itself as the guess, and its
  extent is then measured by tracing ({ref}`sec_design_simulators_on_demand`). This was checked
  against a simulator's own record of its loci, but isn't part of _giglib_.

(sec_design_finding_homology_search)=

## Searching from a guess, in both genomes

**Stepping from a guess.** Trace `x` up, recording its path: the node, the iedge and the position
at each step. Given a guess `y` in `v`, trace it up too, and find the most recent node `A` on both
paths, where `x` is at position `a_x` and `y` at `a_y`.

- If `a_x = a_y`, `x` and `y` are homologous, through `A`.
- Otherwise, map `a_x` back down `y`'s path, through the inverse of each iedge on it. This needs
  no index of iedges by parent, as the path records them. If `a_x` stays within each iedge's parent
  interval, it reaches a homologue of `x` in `v`. If it leaves one, the end of that iedge is a better
  guess, and only the part of the path below it needs tracing again.

Where the genomes are colinear, the step corrects the guess by exactly the indels between it and
the homologue, so few steps should be needed, and each costs about the depth of the graph, whatever
the lengths of the genomes.

For example, here `u` has gained 5 positions (an insertion, in green) since its common ancestor
with `v`, `A`, and `v` has lost 10 (a deletion, the black mark). Position 60 of `u` is traced up
(blue) to position 55 of `A`. The guess in proportion to the genomes' lengths, position 51 of `v`, is
traced up (dashed) to position 61 of `A`, so isn't homologous. Mapping 55 back down the guess's
path, through the inverse of the same iedges (orange), gives position 45 of `v`, the homologue, in
one step: the guess is corrected by the difference the indels make. The search also returns the
whole block of homology around the two positions (shaded, as described next): the stretch that
reaches `A` through the same iedges in both genomes, which ends on the left where `v`'s iedge from
`A` starts, after the deletion.

```{code-cell}
:tags: [hide-input]

import matplotlib.pyplot as plt

import giglib as gigl
from giglib.tools import viz

tables = gigl.Tables()
A = tables.nodes.add_row(2)
U = tables.nodes.add_row(1)  # u's parent
V = tables.nodes.add_row(1)  # v's parent
u = tables.nodes.add_row(0)
v = tables.nodes.add_row(0)
# U has 5 new positions at 10 (an insertion), and V has lost A's positions 20 to 30 (a deletion)
tables.iedges.add_row(U, A, child_left=0, child_right=10, parent_left=0, parent_right=10)
tables.iedges.add_row(U, A, child_left=15, child_right=105, parent_left=10, parent_right=100)
tables.iedges.add_row(V, A, child_left=0, child_right=20, parent_left=0, parent_right=20)
tables.iedges.add_row(V, A, child_left=20, child_right=90, parent_left=30, parent_right=100)
tables.iedges.add_row(u, U, child_right=105)
tables.iedges.add_row(v, V, child_right=90)
tables.sort()
tables.validate()

x = 60
guess = x * 90 // 105  # in proportion to the genomes' lengths
block = tables.find_homology_block(u, v, x, guess=guess)
y = block.map.position(x)  # the homologue found
x_path, guess_path, y_path = tables.lineage(u, x), tables.lineage(v, guess), tables.lineage(v, y)
# (the positions described in the text, so that the build fails if they change)
assert (guess, x_path[-1].position, guess_path[-1].position, y) == (51, 55, 61, 45)

gig = tables.copy().graph()
rows = [[A], [U, V], [u, v]]
layout = viz.inheritance_layout(gig, rows)
shade = "#fde0c5"
features = {
    A: {"block": ([block.mrca_segment.left], [block.mrca_segment.right], shade)},
    U: {"insertion": ([10], [15], "tab:green")},
    V: {"deletion": ([20], [21])},
    u: {"insertion": ([10], [15], "tab:green"), "block": ([block.u.left], [block.u.right], shade)},
    v: {"deletion": ([20], [21]), "block": ([block.v.left], [block.v.right], shade)},
}
fig, ax = plt.subplots(figsize=(10, 3.5))
viz.plot_inheritance(
    gig, rows, features=features, marks={"deletion"}, labels={A: "A", U: "", V: "", u: "u", v: "v"}, ax=ax
)
feature_legend = ax.get_legend()


def draw(path, **kwargs):
    # A lineage, through the middle of each genome's bar (0.3 high), at its position there
    points = [(layout[step.node][0] + step.position + 0.5, layout[step.node][1] + 0.15) for step in path]
    return ax.plot(*zip(*points), marker="o", markersize=4, **kwargs)[0]


lines = [
    draw(x_path, color="tab:blue", label=f"lineage of x = {x} in u"),
    draw(guess_path, color="0.4", linestyle="--", label=f"lineage of the guess, {guess} in v"),
    draw(y_path, color="tab:orange", label=f"{x_path[-1].position} in A, mapped down: {y} in v"),
]
ax.legend(handles=lines, loc="lower left", bbox_to_anchor=(1, 0), frameon=False)
ax.add_artist(feature_legend)
plt.show()
```

**Blocks, not just positions.** Each step of a lineage goes through an iedge, whose child interval,
mapped back to the start genome, is a stretch of it that goes the same way, with the same map.
Intersecting these up to `A` gives the *span* of the lineage: the interval of `u` around `x` (its
"local tree") that reaches `A` through the same iedges, and likewise in `v` around the homologue.
Mapped into `A`'s coordinates, the overlap of the two spans is a block of homology (an interval
of `u`, an interval of `v`, and one map between them), for one extra intersection per step. It is
the part of a maximal block ({ref}`sec_design_homology`) reached through these iedges, so it can be
shorter: the next part, with the same map but through other iedges, is found by walking along the
chain. Only the
iedges below `A` limit it, so a span ends at the nearest breakpoint (a recombination, or an indel)
between `x` and its MRCA with `v`: roughly 1 / (`r` × the time to the MRCA), a few kb for human-like
rates, or less where indels are dense.

**Walking along the chain.** From a block, the next one starts at its end, with the same offset as a
guess, so it usually takes one step. So whether a long enough chain of blocks runs through a break
(see {ref}`sec_design_recombination_sampling`) can be found by walking along the chain from the
block containing the break, in both directions, until `L` positions are covered or a gap of more
than `g` is reached. This takes one search per block within `L` of the break (a few, if blocks are
a few kb), and is local in both genomes. How the walk handles gaps, repeats and inversions is
described with {ref}`placing crossovers <sec_design_recombination_stabbing>`.

**Bisection, as a fall-back.** Along an allelic chain, homologous positions are in the same order
in both genomes, so the sign of `a_x - a_y` says on which side of `y` the homologue is. Bisecting on
it takes about log₂ of the length of `v` steps (26 for 50 Mb), for cases where stepping fails (e.g.
where the first shared node is old, and the path down leaves many iedges). Within an inversion the
sign is reversed, which is itself a signal.

**Windows in both genomes.** Once an offset `d` for a break `b` is known, the homology near the
break can be found by tracing a window of `u` around `b` and a window of `v` around `b + d`
(`find_homology` would need `v_left` and `v_right`, as well as `u_left` and `u_right`). Then a long
enough chain found within the windows certainly exists, but homologues outside `v`'s window, such
as other offsets in `D(b)` (from paralogous chains, or copies of a CNV), are missed.

**Caching traced lineages.** When a position's lineage is traced, the map from `u` to each node
on the path holds for the whole span below that node. Keeping it, keyed by span, means that later
queries within the span take one lookup rather than a trace. Stepping, bisection and
widening windows all make queries near earlier ones, so this is a local index, built only where it
is used, with nothing to keep up to date at birth.

**How far a lineage goes.** Tracing a position costs one step (a binary search of a node's iedges)
per node on its lineage. In an msprime genealogy, or a simplified graph, that is the coalescent nodes
above it, about `2 ln n` for `n` genomes, so tens of steps. In a forward simulation that hasn't been
simplified, it is every generation, so can be thousands, which is where caching, or the index, gains
most.

**Using the index for single positions.** Fragmentation increases the number of pieces in each
genome's map ({ref}`sec_design_homology_index_fragmentation`), but a lookup of one position is a
binary search, so its cost only grows with the logarithm of that number. And as the index keeps
each genome's pieces sorted by their ancestral positions too, it finds the homologue of `x` in `v`
by a lookup in each, with no guess: the search above, without the index, is a way to do that second
lookup by tracing guesses up. The index doesn't give MRCAs, but doesn't need them for allelic
homology: two positions are the same copy if they reach the same position of the first kept
ancestor that they share.

## Starting guesses

- **Proportional:** `y = x × length(v) / length(u)`. A cold start, good for mostly colinear genomes.
- **A nearby offset:** the allelic chain is continuous, so the offset at the nearest known homology
  (e.g. of a previous crossover between the same genomes, or a previous window) is usually exact, or
  off by a few indels.
- **Anchors, as in genome alignment:** find the homologues of a few positions spread along `u`
  (e.g. by stepping), chain them with the rule used for blocks (the longest path through each, see
  {ref}`sec_design_recombination_sampling`), and interpolate between them. Seed-and-chain
  aligners (e.g. minimap2) find the line in a dot plot in the same way: from a few points, not by
  computing the plot.
- **Landmarks:** the positions of a few anchor coordinates, kept by a simulator for each genome and
  updated at birth (see {ref}`sec_design_homology_index_simulations`), give a window of `v` with
  no search. They belong to a simulator or a tool, not to the GIG, which stays reference-free.

## What a search finds

Searching from a guess finds *a* homologue along the chain that the guess starts on, not
necessarily the *closest* one, which can be elsewhere (e.g. a recent copy of the region, in `v`).
So, for each use:

- **Crossovers:** it is a slightly different rule from listing every allowed crossover, which uses
  the homology through each position's first MRCA. How the two differ, and how often, is in
  {ref}`sec_design_recombination_stabbing`.
- **Features:** it finds one copy of a feature, so a feature duplicated in a genome is found once
  (see {ref}`sec_design_simulators_on_demand`).

## Experiments

1. **Stepping** (done, {pr}`305`, `evaluation/two_point.py`): from the proportional guess, the true
   block in 99.6 to 100% of searches, never a wrong one, in about 1.1 steps and 0.1 ms, at 1 to 50 Mb;
   lineages of about 6 nodes; blocks of about 2 kb.
2. **Bisection:** not needed so far, as stepping rarely fails from the proportional guess.

The experiments on placing crossovers by stabbing are in {ref}`sec_design_recombination_stabbing`.

**Simulations to test them on**, from what exists now to what would need building:

- **msprime, converted** (case `genome_length`, with microsatellites or other indels): a realistic
  ancestry at 50 or 100 Mb, in seconds. The alignment's coordinates give the true allelic homology
  of every position, so stepping can be checked against it at any scale.
- **The same, continued forward** for a few generations (with `run_from_tree_sequence`), adding recent structure,
  and the meioses whose crossovers are to be placed.
- **Structural variants laid on an msprime genealogy** (the restricted case in
  {ref}`sec_design_recombination_maps`): inversions, duplications and TE copies at chromosome scale,
  with known truth, without needing a fast forward simulator.
- **Small adversarial simulations** (e.g. {ref}`single-origin <sec_tools_simulation_single_origin>`,
  in which everything is homologous), for the cases where a guess can find the wrong copy.

Each check against the exact rule needs `find_homology` over the whole genomes, which is slow but
linear (seconds per pair at 50 Mb), so can be done for a sample of pairs.
