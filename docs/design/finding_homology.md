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

**Status: Proposed**, except searching from a guess, blocks from the spans of lineages, and
placing crossovers with them, which are **Implemented** ({meth}`~giglib.Tables.find_homology_block`
and {meth}`~giglib.Tables.lineage`, after a prototype in {pr}`305`; and
{func}`~giglib.tools.recombination.sample_crossover`, see
{ref}`below <sec_design_finding_homology_crossovers>`). Ideas for finding what is homologous to a position or window of one genome
without tracing the whole of another, gathered here so that they can be compared, by experiment, at
chromosome scale. Related: {issue}`102` (placing crossovers by sampling), {issue}`140` (the
homology index), {issue}`294` (realistic, chromosome-scale simulations),
{ref}`sec_design_homology`, {ref}`sec_design_recombination_sampling`,
{ref}`sec_design_homology_index`, {ref}`sec_design_performance`.

## Summary

- **The question** is usually local: "what in `v` is homologous to position `x` (or a window around
  it) of `u`?", e.g. to place a crossover. But {meth}`~giglib.Tables.find_homology` traces the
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
Mapped into `A`'s coordinates, the overlap of the two spans is a whole block of homology (an interval
of `u`, an interval of `v`, and one map between them), for one extra intersection per step. Only the
iedges below `A` limit it, so a span ends at the nearest breakpoint (a recombination, or an indel)
between `x` and its MRCA with `v`: roughly 1 / (`r` × the time to the MRCA), a few kb for human-like
rates, or less where indels are dense.

**Walking along the chain.** From a block, the next one starts at its end, with the same offset as a
guess, so it usually takes one step. So whether a long enough chain of blocks runs through a break
(see {ref}`sec_design_recombination_sampling`) can be found by walking along the chain from the
block containing the break, in both directions, until `L` positions are covered or a gap of more
than `g` is reached. This takes one search per block within `L` of the break (a few, if blocks are
a few kb), and is local in both genomes.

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

## What changes

Searching from a guess finds *a* homologue along the chain that the guess starts on, not
necessarily the *closest* one, which can be elsewhere (e.g. a recent copy of the region, in `v`).
So it is a different rule from the one used to place crossovers
({ref}`sec_design_recombination_sampling`), under which whether a crossover is allowed depends
only on the closest homologues. The choices are:

1. **Accept a rule that follows the chain,** arguably closer to allelic homology, and measure how
   often it differs from the closest-homologue rule.
2. **Use the search only to propose,** and keep the exact test, tracing `v` widely only where the
   proposal is uncertain.

(sec_design_finding_homology_crossovers)=

## Placing crossovers by stabbing, as implemented

{func}`~giglib.tools.recombination.sample_crossover` ({pr}`314`) places a crossover between genomes
`u` and `v` by the rules of {func}`~giglib.tools.recombination.allowed_crossovers` (in a long
enough colinear chain of homology, in the same orientation, outside excluded regions), checking
only the homology near a proposed break, rather than listing every allowed crossover.

**Where the homology to chain comes from.** The chains can be built from homology found in four
ways, from the most global to the most local:

1. **All the homology** (`mode="all"`, as a {func}`homology plot <giglib.tools.viz.plot_homology>`
   draws by default), including the remote homology between paralogous copies. Not used, as the
   chaining would then have to tell allelic chains from paralogous ones.
2. **The homology through each lineage's first MRCA, over the whole of both genomes**
   ({func}`~giglib.tools.recombination.allowed_crossovers`, with `find_homology` in its default
   mode, `"first_mrca"`): chain all the blocks ({func}`~giglib.tools.homology.longest_paths`), list
   every allowed break, and choose one uniformly. Its cost grows with the lengths of both genomes
   (about 2.4 s per meiosis at 50 Mb). This is the fall-back of `sample_crossover`.
3. **A window of `u`, against the whole of `v`** (`find_homology` with `u_left` and `u_right`,
   {pr}`271`): local in `u` only, so its cost still grows with the length of `v`. Not used to place
   crossovers.
4. **Stabs in both genomes** (`sample_crossover`, below): each stab is a search from a guess, as
   above, so the cost is local in both genomes (about 1 ms per meiosis at 50 Mb, whatever the
   genomes' lengths).

**The algorithm:**

1. **Propose** a break `b` of `u` (between its positions `b - 1` and `b`) uniformly, and reject it
   straight away, before any tracing, if either position is excluded (e.g. in a microsatellite or
   a centromere).
2. **Stab** it: {meth}`~giglib.Tables.find_homology_block` finds the block of homology containing
   `b`, searching from a guess in `v` in proportion to the genomes' lengths (as described above).
   Reject the break if no block is found, if the block is reversed, if `b - 1` isn't in the same
   block (or in a block just before it with the same map), or if the break in `v` is excluded.
3. **Walk along the chain** from that block, in both directions, usually one stab per block. The
   next block must be colinear with the last: the same orientation, after it in both genomes, with
   gaps of at most `max_gap` in each. What lies in a gap doesn't matter, as a chain's length is the
   stretch of `u` it spans (from the start of its first block to the end of its last, including
   the gaps), so the walk first stabs at the far end of the largest gap allowed, `max_gap` past the
   end of the last block, with its offset as the guess. That finds the next block if it is longer
   than `max_gap` (as most are), and skips anything shorter in between, such as a microsatellite
   whose length differs, in one stab. Otherwise, the gap is searched from its start, skipping
   blocks that aren't colinear (e.g. a paralogous repeat unit, where `u` has more units of a
   microsatellite than `v`). As more than one block can come next, and the first found may lead
   nowhere when another leads further, this is a depth-first search, following each block at most
   once (how far a block reaches doesn't depend on how it was reached); it only backtracks at dead
   ends, so usually costs the same as a single walk. Accept the break once the chain spans
   `min_chain_length` positions of `u`, and reject it if no chain does. The length is measured in
   `u` only (the genome whose break is proposed), so a chain can span a slightly different length
   of `v`, and swapping the genomes can change which breaks are allowed, so which is `u` is a
   choice for the caller.
4. **Fall back** after `max_tries` (by default 100) rejections in a row to listing every allowed
   crossover, and choosing one uniformly, so that a crossover is found if one is allowed (e.g.
   when most of `u` is excluded).

For example, here genomes `u` and `v` differ by a deletion of 3 positions (at 30 in `v`), an
extra repeat unit of 4 positions in `v` (a copy of the unit before it, at 60), and an inversion
(from 85 in `u`). This homology plot shows the stabs made by `sample_crossover` for a break at 45,
with `max_gap` of 6 and `min_chain_length` of 70: each is a point at the position of `u` stabbed
and the guess in `v` (a cross if the block found is reversed, so can't continue the chain), and the
blocks found are shaded:

1. The stab at the break, from the guess in proportion to the genomes' lengths, finds the block
   containing it, from 33 to 64 of `u`.
2. Walking right, the stab `max_gap` past the block's end, guessing the same offset, finds the
   next block, skipping the extra repeat unit (the short line above the diagonal) in one stab. The
   guess is corrected by the unit's length.
3. The next stab finds only the inversion, which can't continue the chain, and so does
4. the search of the gap from its start, so the chain ends on the right, at 85.
5. Backtracking, the search of the first block's gap finds the second block again, which has
   already been followed (a cheap stab, as it reuses the lineages traced before).
6. Walking left, one stab past the deletion finds the block from 0 to 30, so the chain spans 0 to
   85 of `u` (the arrow): at least `min_chain_length`, so a crossover is allowed at the break.

```{code-cell}
:tags: [hide-input]

from giglib.tools import recombination

tables = gigl.Tables()
A = tables.nodes.add_row(1)
u = tables.nodes.add_row(0)
v = tables.nodes.add_row(0)
tables.iedges.add_row(u, A, child_right=120)
# v differs from A (and u) by a deletion of A's 30-33, an extra copy of A's 60-64 after it, and an
# inversion of A's 85-100, as (child_left, child_right, parent_left, parent_right)
for child_left, child_right, parent_left, parent_right in [
    (0, 30, 0, 30), (30, 61, 33, 64), (61, 65, 60, 64), (65, 86, 64, 85), (86, 101, 100, 85), (101, 121, 100, 120)
]:
    tables.iedges.add_row(
        v, A, child_left=child_left, child_right=child_right, parent_left=parent_left, parent_right=parent_right
    )
tables.sort()
tables.validate()


class RecordStabs:
    # The tables, recording each stab (each call of find_homology_block) and the block it finds
    def __init__(self, tables):
        self.tables, self.stabs = tables, []

    def find_homology_block(self, u, v, position, **kwargs):
        block = self.tables.find_homology_block(u, v, position, **kwargs)
        self.stabs.append((position, kwargs["guess"], block))
        return block


class ProposeBreak:
    # A stand-in for a random number generator, always proposing the same break
    def __init__(self, at):
        self.at = at

    def integers(self, low, high):
        return self.at


recorded = RecordStabs(tables)
crossover = recombination.sample_crossover(
    recorded, u, v, ProposeBreak(45), u_length=120, v_length=121, min_chain_length=70, max_gap=6
)
print("Breaks in u and v:", crossover)
# (the stabs described in the text, so that the build fails if they change)
assert [x for x, _, _ in recorded.stabs] == [45, 70, 91, 85, 64, 26]
assert crossover == (45, 42)

fig, ax = plt.subplots(figsize=(6.5, 6.5))
viz.plot_homology(tables.copy().graph(), u, v, mode="first_mrca", ax=ax, cmap="Greys", linewidth=1.5)
ax.figure.axes[-1].remove()  # (no colour bar: all the homology is through A)
ax.axvline(45, color="tab:red", linestyle=":", linewidth=1)
ax.annotate("break", (45, 121), color="tab:red", ha="center", va="bottom")
shaded = set()
for i, (x, guess, block) in enumerate(recorded.stabs, start=1):
    usable = block is not None and not block.is_reversed
    if usable and block not in shaded:
        shaded.add(block)
        ax.plot([block.u.left, block.u.right], [block.v.left, block.v.right], color="tab:orange", linewidth=6, alpha=0.5)
    ax.plot(x, guess, "o" if usable else "x", color="tab:blue", markersize=6)
    ax.annotate(str(i), (x, guess), xytext=(-10, 4), textcoords="offset points", color="tab:blue")
ax.annotate("", (0, -6), (85, -6), arrowprops=dict(arrowstyle="<->", color="tab:orange"))
ax.annotate("the chain", (42, -6), xytext=(0, 3), textcoords="offset points", color="tab:orange", ha="center")
ax.set_xlim(0, 120)
ax.set_ylim(-10, 121)
ax.set_xlabel("position in u")
ax.set_ylabel("position in v")
plt.show()
```

**Breaks in repeats that aren't excluded.** Excluded regions are rejected before any tracing, but
a break can fall in a repeat that the caller hasn't excluded:

- **In a microsatellite,** whose repeat units are homologous to each other as far as the GIG records
  them as copies: units gained by expansion are copies of a unit, and
  {func}`giglib.tools.indels.from_tree_sequence` makes all the units of a microsatellite copies of
  one unit of a repeat ancestor, but the units of founders with no such history (e.g. those of
  `run()` in the microsatellite simulator) are distinct positions, so a stab among them behaves as
  in any other sequence. Where units are copies, the stab finds whichever unit the search reaches
  from the guess: the allelic one, or one shifted by a whole number of units. As for any break, it
  is accepted if a chain of colinear blocks through that block, with gaps of at most `max_gap` in
  each genome, spans `min_chain_length` positions of `u`: e.g. through the flanks either side (as
  when the walk skips microsatellites), if the shifted block is within `max_gap` of each flank in
  both genomes, or within the array alone, if it is long enough. With a shifted
  unit, the break in `v` is shifted by whole units too, and the child's array has a different
  number of units from either parent's: an *unequal crossover*. The GIG records this correctly,
  and it is a real mechanism (the centromere of the microsatellite simulator stands in for it on
  purpose), but it would change microsatellites' lengths at a rate set by the crossover rate, on top
  of their mutation model. A simulator that keeps its own record of each microsatellite's units
  (e.g. {class}`~giglib.tools.simulation.microsatellites_forward.DTWF_microsatellite_sim`) must
  update it: that simulator maps each parent's loci into the child, joining the two pieces of a
  locus that a crossover cuts. If no such chain is long enough,
  the break is rejected.
- **In a recent copy of a transposable element that `v` lacks at that site.** The copy's lineage
  goes up through the transposition to its source, elsewhere in an ancestor, while the guess's goes
  up from the allelic site, so mapping back down the guess's path soon leaves an iedge, and the
  search steps outwards a span at a time. Either it gives up (after `max_steps`), and the break is
  rejected, or it finds `v`'s copy of the source element, which is ectopic (see below). Rejecting
  the break is right, as `v` has nothing allelic there. If the element (with any colinear blocks
  next to it) is shorter than `min_chain_length`, listing wouldn't allow a break there either, so
  a search that gives up doesn't bias where crossovers go. But if it is longer, listing allows an
  ectopic crossover there, which a search that gives up misses, so sampling favours other breaks:
  the bias described below.

**Avoiding ectopic crossovers.** The walk in step 3 is what keeps crossovers allelic, as
{ref}`sec_design_recombination_rules` recommends. A stab within a copy of a transposable element
can find a homologue in another copy, elsewhere in `v`; but the sequence either side of a copy
elsewhere is unrelated, so its colinear chain is only about as long as the element, and with
`min_chain_length` much longer than an element, the break is rejected. Long segmental duplications
pass this test, as they do when listing (both are long colinear chains): telling them apart needs
other information (see {ref}`sec_design_homology`).

**Choosing `min_chain_length`.** So it should be longer than the longest stretch of paralogous
sequence in the genome, not just than the homology a crossover needs (a few hundred positions to
about 1 kb). That is the longest run of adjacent copies, in the same order, rather than the longest
single copy, as the walk joins colinear blocks within `max_gap` of each other: two adjacent 10 kb
copies of a TE (e.g. a tandem pair, or one nested in another) form a 20 kb chain with two adjacent
copies elsewhere. In genomes full of LTR retrotransposons, such as maize, single copies are up to
about 10 to 20 kb long, so `min_chain_length` would be about 20 kb or more (more where copies are
often adjacent), rather than the 1 kb used so far. (A rule needing
colinear, allelic sequence on both sides of a break, rather than a total length, would express this
more directly, but needs the walk to go a set distance in each direction.) A longer chain costs
more: the walk takes about one stab per block, and blocks end wherever the coordinates of `u` and
`v` shift (e.g. at a microsatellite that differs) or a lineage's iedge ends (at a recombination
breakpoint), so it grows in proportion to `min_chain_length`. Measured at 10 Mb (10 diploids from
msprime, a microsatellite every 2 kb, `evaluation/chain_length.py`), the blocks walked are about
1 kb long, about 60% of them continuing with the same offset (ending at a recombination breakpoint
rather than a shift), and a crossover takes:

| `min_chain_length` | Stabs | Time |
|---|---|---|
| 1 kb | 1.3 | 0.24 ms |
| 10 kb | 8.2 | 0.54 ms |
| 20 kb | 16.5 | 0.96 ms |
| 100 kb | 85 | 4.3 ms |

Before chains were measured by their span, and the walk stabbed at the far end of a gap first
({pr}`350`), it took twice as many stabs (33 at 20 kb, 180 at 100 kb), about half of them to step
past paralogous repeat units one at a time, and 2.5 times as long.

with almost every proposed break accepted (1.02 proposals per crossover). Before {pr}`324`, the walk
ended at the first block that wasn't colinear, usually a paralogous repeat unit within a
microsatellite, so long chains were rarely found: 20 kb took 3.4 proposals per crossover, and 100 kb
took 47, falling back to listing in 31% of crossovers (0.4 s each). A longer chain still rejects
more breaks where chains are broken by large insertions (e.g. TEs present in only one genome),
which means more proposals, and more often the fall-back.

**Differences from listing every allowed crossover:**

- **Which homologue:** the stab finds *a* homologue along the chain the guess starts on, not
  necessarily the one `allowed_crossovers` would use (it finds homology in mode `"first_mrca"`): if
  the guess falls in an older, paralogous copy of a region, while the allelic copy meets `u` more
  recently, a crossover can be placed in the older copy, which listing wouldn't allow (an example
  is a test of {func}`~giglib.tools.recombination.sample_crossover`). This didn't happen in 1,600
  sampled crossovers, in simulations with many duplications.
- **Overlapping blocks** in `v` (e.g. at copy-number variants) aren't followed by the search,
  rather than being trimmed; and the longest paths of `allowed_crossovers` don't follow a block cut short at its end,
  as greedy chains could ({issue}`313`).
- **Several offsets** at one break (a region with several copies in `v`) give the one found from the
  guess, rather than any of them.

**When a search fails, and the limits used.** Two limits are not principled: a search from a guess
gives up after `max_steps` (20) guesses, and the sampler falls back after `max_tries` (100)
rejections. In the measurements so far, a search from the proportional guess takes 1.05 to 1.2
steps on average, and at most 3 (in 3,000 searches, at 1, 5 and 50 Mb), so the first limit is
almost never reached; it was only reached from guesses 10 kb away, where stepping outwards a span
at a time is slow. But a failed search isn't neutral: a break whose search *gives up* is rejected as
if no crossover were allowed there, which would bias crossovers away from places where searching is
hard (e.g. next to large indels or rearrangements), and the fall-back only follows 100 rejections in
a row, so doesn't correct it. Two things to do:

1. **A principled stopping rule,** rather than a count: stop stepping when a step doesn't bring the
   guess closer (or repeats one), and then fall back to a search that can't fail, such as bisection
   between the last two guesses (as above), or the exact search without a guess (which traces all
   of `v`, but only for the rare breaks that need it). A failed search would then mean "no
   homologue", not "ran out of tries".
2. **A test of the distribution,** not just that each crossover is allowed: compare the breaks
   chosen with the uniform distribution over the breaks `allowed_crossovers` allows (e.g. a
   chi-squared test), in simulations with indels and duplications, and count how often stabbing
   fails because a search gave up, which should be about never.

**Cost** ({pr}`314`, {pr}`319`): about 1 ms per meiosis at 50 Mb, whatever the population size,
against about 2.4 s when listing; a stab costs about 0.1 ms, so with `min_chain_length` of 1,000
a break takes about 1.4 stabs (see above for longer chains).

**Faster still,** roughly in order of payoff:

- **Reuse lineages within a meiosis** (done, {pr}`332`): the stabs of a walk trace lineages near
  each other, which share most of their steps. Each step of a lineage records the span over which
  every iedge below it is shared, so the steps of the last lineage whose spans contain a new
  position are still valid, and only the rest is traced (the `cache` of
  {meth}`~giglib.Tables.find_homology_block`, one per crossover in the sampler). At 10 Mb (20
  diploids, 50 generations forward from msprime founders, then simplified), a crossover took 0.37
  rather than 0.76 ms for chains of 20 kb, and 1.78 rather than 4.70 ms for 100 kb. What remains
  per stab grows with the length of the lineage (each reused step's position, and the lookup of
  the nodes shared with the other lineage, are rebuilt): keeping those between stabs would make a
  stab's cost depend only on the iedges that change.
- **Better guesses:** the offset at a parent's previous crossover, or landmarks kept by the
  simulator, would make the first guess exact more often (it already almost always is).
- **A compiled lineage:** most of the remaining cost is a Python step per node.
- **The homology index, or caching by span across meioses,** if lineages get deep (e.g. in long
  simulations that aren't simplified often).
- **Bisection,** only if guesses far from the truth become common (e.g. after many rearrangements).
- **Cheaper long chains,** if `min_chain_length` is large: cross blocks with the same offset in one
  step, by finding where the next shift or the end of a lineage's iedge is, rather than stabbing
  each block (about 60% of blocks end at recombination breakpoints, not at shifts, so this would
  take about 40% as many stabs; knowing that the offset continues needs the ancestry above the
  breakpoint, so this needs something like the homology index); or stab only at the
  ends of the chain (`min_chain_length / 2` either side of the break) and accept if both are
  colinear with the break, with offsets differing by no more than the gaps allowed between them,
  plus a few stabs in between to catch an inversion or a paralogous insertion. The second takes a
  constant number of stabs, but can miss a short interruption between them.

## Experiments

1. **Stepping** (done, {pr}`305`, `evaluation/two_point.py`): from the proportional guess, the true
   block in 99.6 to 100% of searches, never a wrong one, in about 1.1 steps and 0.1 ms, at 1 to 50 Mb;
   lineages of about 6 nodes; blocks of about 2 kb.
2. **Bisection:** not needed so far, as stepping rarely fails from the proportional guess.
3. **Walking along the chain** (done, {pr}`314`): about 1 ms per meiosis; every sampled crossover
   allowed by `allowed_crossovers` (1,600 crossovers).
4. **The distribution of crossovers** (to do): sampled breaks against the uniform distribution over
   allowed breaks, and how often searches give up (see above).
5. **The cost of a longer chain** (done, {pr}`324`, `evaluation/chain_length.py`): in proportion to
   `min_chain_length`, about 0.85 stabs per kb since {pr}`350` (1.7 before; see above); about 60%
   of the blocks walked end at recombination breakpoints, so crossing same-offset blocks in one
   step would save most of the rest.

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
