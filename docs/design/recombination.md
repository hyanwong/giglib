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

(sec_design_recombination)=

# Recombination

**Status: Proposed.** How simulators can use homology (see the {ref}`homology design note <sec_design_homology>`) to restrict
recombination in plausible ways. The rules here are simulator approximations, to be tested
({issue}`202`), and are *policy* for each simulator to choose, built on the *mechanism* that
_giglib_ provides. Related: {issue}`121` (transposable element simulations), {issue}`83` (stopping
"weird" crossovers), {issue}`186` (gene conversion versus crossovers), {issue}`102` and {issue}`86`
(faster breakpoints).

## Summary

- **Homologous does not mean "can cross over".** Copies of a transposable element (TE), or the
  two copies of a duplicated region, are homologous too. A crossover between them is non-allelic
  (ectopic) recombination, which creates rearranged chromosomes, so is rare. Gene conversion
  between them is more common.
- **Allelic homology is long, and colinear.** Two positions at the same place on homologous
  chromosomes are surrounded by more homologous material, in the same order and orientation. Two
  copies of a TE at different places are not: their flanking DNA is unrelated. This makes long,
  colinear homology a good proxy for allelic homology, without a reference (though not a perfect
  one: e.g. long segmental duplications are long and colinear too).
- **Long, colinear homology is found by chaining** homology blocks across small gaps (see
  {ref}`the homology design note <sec_design_homology>`), so rules for crossovers can be based on chains.
- **Policy belongs to simulators, mechanism can be in giglib.** The *rules* for recombination
  (where crossovers may happen, thresholds and rates) are choices for each simulator, not part of
  _giglib_'s model.

(sec_design_recombination_rules)=

## Rules for recombination

These would be options of a simulator, not part of _giglib_'s core. Those shared by several
simulators are in {ref}`giglib.tools.recombination <sec_tools_recombination>`:

- **Crossovers** are placed only in chains at least `L` positions long, and at least some margin
  from the ends of the chain (as a crossover needs homology either side of it). Within such a
  chain, the crossover position in `u` gives the position in `v` through the block that contains
  it. Positions within the gaps of a chain can't carry a crossover, as they have no homologous
  position in the other genome.
- **Crossovers need the same orientation:** a chain in the opposite orientation to the main
  allelic chain (e.g. a heterozygous inversion) is excluded, however long it is, so crossovers
  within heterozygous inversions are suppressed (the existing simulators already skip reversed
  homology). This is an approximation, not a consequence of the chains: a long reversed chain is
  still long homology. Modelling the crossovers that do happen within inversion loops, and their unbalanced
  products, is an open question.
- **Gene conversion** copies a short tract from one homologous region into another, so only needs
  a block at least as long as the tract. It can use any block, including paralogous ones (e.g.
  between TE copies, or within the repeats of a centromere), which is non-allelic gene conversion.
- **Rates** could depend on the length of a chain (e.g. non-allelic recombination between long
  segmental duplications), and on the TMRCA at the position concerned (as a proxy for divergence),
  rather than using fixed thresholds.

For example, a TE simulation ({issue}`121`) could use a chain length `L` much longer than a TE, a
gap `g` at least as long as a TE (so that a TE inserted in only one of the two genomes doesn't
break the allelic chain), and allow gene conversion between TE copies. Crossovers would then
happen only between allelic positions, without the simulator needing to record which material is
part of a TE.

(sec_design_recombination_sampling)=

## Placing crossovers by sampling

**Status: Proposed** ({issue}`102`), **but implemented differently:** rather than tracing a window
of `u` against the whole of `v`, as below,
{func}`~giglib.tools.recombination.sample_crossover` *stabs* a proposed break with
{meth}`~giglib.Tables.find_homology_block`, which searches for its homologue locally, from a guess
in `v`, and walks along the chain of blocks from there (see {ref}`sec_design_finding_homology`).
Each proposal is local in both genomes, so its cost doesn't grow with their length (though if
`max_tries` proposals are rejected, e.g. when most of `u` is excluded, it falls back to listing every
allowed crossover, which does). But it follows the chain the guess starts on, rather than finding
every offset `D(b)` of a break, so it differs from the rule below where a region of `u` has several
copies in `v`, and can even use a copy that the current rule wouldn't allow, through an older
ancestor than the region's allelic copy (this didn't happen in simulations with many duplications). The window design is kept as the
exact alternative. How to place a crossover by the rules above without finding all the homology
between the two genomes, which takes most of the time of the simulators that place crossovers by
homology (see the comparison with _tskit_ in the
[evaluation findings](https://github.com/hyanwong/giglib/blob/main/evaluation/README.md)).
Experiments are needed to decide whether it works (listed at the end).

**The current method.** {func}`~giglib.tools.recombination.allowed_crossovers` finds the homology
between the whole of `u` and the whole of `v` (in mode `"first_mrca"`), and lists every allowed
*crossover*: a pair `(b, d)` of a break `b` of `u` (between its positions `b - 1` and `b`) and an
offset `d`, such that both positions are in a block through which a chain at least `L` long passes
(the longest path through it, see below), in the same orientation, with map `x → x + d`. The break
in `v` is then at `b + d`.
{func}`~giglib.tools.recombination.random_crossover` chooses one of these uniformly. Its cost
grows with the lengths of both genomes, and with the depth of the graph, however few
crossovers are needed.

**The idea.** Choose a break `b` of `u` first, then find out whether a crossover is allowed there,
by looking only at the homology near `b`, and choose again if not (rejection sampling). The
difficulty is that "near" has no fixed size: whether `b` is in a chain at least `L` long depends
on how far the chain through it extends, and in principle on the gaps along it. The method below
avoids fixing a window: it widens the window until the answer is known, and is defined so that
the answer does not depend on the window.

### A rule that only depends on the homology near a break

The current rule depends on the whole genomes in two ways, which a local search can't reproduce:

1. **Homology** is found in mode `"first_mrca"`, in which each lineage stops at its first MRCA. The
   homology found for one position of `u` depends on what the lineages of *other* positions met,
   so it changes if only part of `u` is traced.
2. **Chains** were found greedily ({func}`~giglib.tools.homology.chains`): first the one with the
   most homology, and so on, each block belonging to exactly one chain. Which chain a block is in
   depends on blocks anywhere in the genomes. (Since {pr}`310`,
   {func}`~giglib.tools.recombination.allowed_crossovers` uses the longest path through each
   block instead, as in point 3 below.)

So the method uses a slightly different rule, chosen so that it only depends on the homology near
`b`:

1. **Homology:** for each position `x` of `u`, its *closest homologues* in `v`: its homologous
   positions with the most recent MRCA (as in mode `"closest_homologues"`, but for `u`'s positions
   only). These are a property of `x` alone, so the same whichever other positions are traced.
2. **Blocks:** a block is a maximal run of positions of `u` that have a closest homologue under the
   same map (the same offset, orientation and chromosome of `v`). The blocks found by tracing a
   window of `u` are the true blocks, cut at the window's ends.
3. **Chains through a block:** blocks are linked as now (in the same order and orientation in both
   genomes, with gaps of at most `g`), but instead of dividing the blocks greedily into chains,
   *every* path of links through a block counts. The crossover `(b, d)` is allowed if `b - 1` and
   `b` are in the same non-reversed block, with offset `d`, and some path through that block is at
   least `L` long (counting overlapping blocks once, as {func}`~giglib.tools.homology.chains`
   does), and `b` and `b + d` are outside the excluded regions.

Each part depends only on the graph and on the positions along the paths through the block. So
whether `(b, d)` is allowed is a property of `(b, d)`, not of how much of `u` was looked at.

### Widening the window until the answer is known

To test a break `b`, trace a window `[b - w, b + w)` of `u`, starting with `w = L` (a path at
least `L` long must cover at least `L` positions of `u`), and look at the paths through the block
that contains `b - 1` and `b`, for each of its offsets `d`:

- **Allowed**, if some path is at least `L` long within the window. Blocks cut at the window's ends
  are only shorter than the true blocks, so this can't be wrong.
- **Not allowed**, if every path ends within the window, at least `g + 1` positions from its ends.
  A link needs the next block to start within `g` positions, so no path can be extended beyond
  the window.
- **Unknown**, otherwise: widen the window on the side(s) where a path could still be extended (e.g.
  doubling `w`), and look again.

Widening only reveals more of the same answer, never changes it. As the closest homologues of a
position don't depend on the window, widening only needs to trace the *new* positions of `u`
(and `v`'s trace can be kept, see {ref}`sec_design_recombination_sampling_cost`). To show that a path is at least `L`
long, the window only needs to cover `L` of its positions in blocks, plus its gaps, each at most
`g`, so the window needed is bounded, and is usually about `L` when gaps are few.

### Illustrations

The figures below are homology plots of the closest homology between two small genomes `u` and `v`
(drawn with {func}`giglib.tools.viz.plot_homology`), with `L = 30` and `g = 8`. Each line is a block,
coloured by its TMRCA (dark for recent, yellow for old). The dotted line is the break `b`, and the
grey band is the window traced: a window of `u`, but the whole of `v`, as all of `v` has to be
traced to find the window's homologues (see {ref}`sec_design_recombination_sampling_cost`). A green circle marks an allowed crossover, at `b` in `u` and
`b + d` in `v`, and a red cross one that is not allowed. The genomes descend from a recent common
ancestor `P`, and some of their material from an older ancestor `R` (show the code to see how).

```{code-cell}
:tags: [hide-input]

import matplotlib.pyplot as plt

import giglib as gigl
from giglib.tools import viz

L, g = 30, 8


def two_genomes(u_pieces, v_pieces, p_length=90):
    # An old ancestor R (with a TE at its positions 100-106), and a recent common ancestor
    # P of u and v, which inherits R's positions 0 to p_length. Each piece of u and v is
    # (child_left, child_right, parent, parent_left), with parent "P" or "R"
    tables = gigl.Tables()
    R = tables.nodes.add_row(10)
    P = tables.nodes.add_row(1)
    u = tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
    v = tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
    tables.iedges.add_row(P, R, child_right=p_length)
    for child, pieces in [(u, u_pieces), (v, v_pieces)]:
        for cl, cr, parent, pl in pieces:
            tables.iedges.add_row(
                child,
                {"P": P, "R": R}[parent],
                child_left=cl,
                child_right=cr,
                parent_left=pl,
                parent_right=pl + cr - cl,
            )
    tables.sort()
    tables.validate()
    return tables, u, v


def show(ax, tables, u, v, b, windows, allowed=(), rejected=(), title=""):
    # A homology plot of the closest homology, with the break b, the windows (each a tuple of
    # half-width, shading and label), and the allowed and rejected crossovers (their
    # positions in v)
    viz.plot_homology(tables.copy().graph(), u, v, mode="closest_homologues", ax=ax)
    ax.figure.axes[-1].remove()  # the colour bar
    for w, alpha, label in windows:
        ax.axvspan(max(b - w, 0), b + w, color="grey", alpha=alpha, lw=0)
        ax.text(b + w, ax.get_ylim()[1], label, ha="right", va="bottom", fontsize=9)
    ax.axvline(b, color="black", ls=":", lw=1)
    for y in allowed:
        ax.plot(b, y, "o", color="green", ms=9, mfc="none", mew=2)
    for y in rejected:
        ax.plot(b, y, "x", color="red", ms=9, mew=2)
    ax.set_xlabel("position in u")
    ax.set_ylabel("position in v")
    ax.set_title(title, pad=16)
```

**Widening the window.** Here `u` starts with 30 positions of new material, with no homologue in
`v`, followed by a chain of blocks of 4 positions, each followed by 3 more positions of new
material in `u` (e.g. a repeat that has expanded in `u`'s lineage):

```{code-cell}
:tags: [hide-input]

u_pieces = [(30 + 7 * k, 34 + 7 * k, "P", 4 * k) for k in range(15)]
tables, u, v = two_genomes(u_pieces, [(0, 60, "P", 0)], p_length=60)
fig, ax = plt.subplots(figsize=(8, 4.5))
show(
    ax, tables, u, v, 32, [(2 * L, 0.1, "w = 2L"), (L, 0.15, "w = L")], allowed=[2],
    title="b = 32: widened, then allowed",
)
plt.show()
```

For the break `b = 32`, the first window, `[2, 62)`, contains 5 blocks of the chain, 20 positions,
fewer than `L`. But the path through `b`'s block runs on to the window's right end (the next block
starts within `g` of it), so the answer is not yet known. Doubling `w` gives the window
`[-28, 92)`, which contains 9 blocks, 36 positions, so the crossover is allowed. Had the chain
stopped inside the first window, more than `g` positions from its right end, the crossover would
have been refused without widening.

### Choosing the crossover

1. Choose a break `b` of `u` uniformly (or in proportion to a recombination rate: see
   {ref}`sec_design_recombination_maps`).
2. If `b` is in a region of `u` excluded from crossovers (e.g. its centromere), choose again (from
   step 1), *before* any tracing. Otherwise, each such break would cost a trace, and the
   fraction `p` of allowed breaks would include the excluded regions.
3. Find the offsets `D(b)` for which `(b, d)` is allowed, as above, which also checks that
   `b + d` is outside the excluded regions of `v` (this needs the offset, so can only be checked
   after tracing).
4. If `D(b)` is empty, choose again (from step 1). Otherwise choose `d` from `D(b)`, and cross over
   between `b` in `u` and `b + d` in `v`.

**The distribution.** The chance of each crossover `(b, d)` is then proportional to `1 / |D(b)|`,
where the current method gives every allowed crossover the same chance. The two agree wherever a
break has at most one allowed offset, i.e. except where `u`'s region is in more than one long
chain in `v`, as in copy-number variants and long segmental duplications. To match exactly,
accept `b` with probability `|D(b)| / M`, for a bound `M` on `|D(b)|`, and then choose `d`
uniformly. Which of these is more realistic is a policy question. With weights `1 / |D(b)|`,
choosing `b` in `u` makes the method asymmetric. So does the rule itself: a chain's length is
the stretch of `u` it spans (including its gaps), which can differ from the stretch of `v` it
spans, so swapping `u` and `v` can change which crossovers are allowed (e.g. a chain spanning 23
positions of `u` but 20 of `v` is long enough for a `min_chain_length` of 23 in one order, but
not the other). So whatever the weights, which parent's genome plays the part of `u` is a choice
for the caller (e.g. at random, if neither should be favoured), not one to make for speed (see
{ref}`sec_design_recombination_sampling_cost`).

**Several offsets.** Here, a region of 15 positions was duplicated in `v`'s lineage, since its
common ancestor with `u`, giving two tandem copies (`v`'s 40-55 and 55-70):

```{code-cell}
:tags: [hide-input]

tables, u, v = two_genomes(
    [(0, 90, "P", 0)],
    [(0, 55, "P", 0), (55, 70, "P", 40), (70, 105, "P", 55)],
)
fig, ax = plt.subplots(figsize=(5, 5))
show(ax, tables, u, v, 48, [(L, 0.15, "w = L")], allowed=[48, 63], title="b = 48: two offsets")
plt.show()
```

Each position of `u`'s 40-55 has two closest homologues in `v`, one in each copy (with the same
MRCA, `P`), so is in two blocks: one with offset 0 (`u`'s 0-55), and one with offset 15 (`u`'s
40-90). Both are longer than `L`, so for `b = 48`, `D(b) = {0, 15}`. A crossover with offset 0
gives a child with two copies, like `v`, and with offset 15, a child with one copy, like `u`.
Neither is ectopic: which copy of `v` is allelic to `u`'s single copy is ambiguous (see
copy-number variation in the {ref}`homology design note <sec_design_homology>`). Sampling gives
each of these crossovers half the chance of a crossover at a break with one offset, such as
`b = 20`, while the current method gives them the same chance, so twice as many crossovers
happen at `b = 48`.

**When few breaks are allowed.** The expected number of choices is `1 / p`, where `p` is the
fraction of `u`'s breaks with an allowed crossover. This is close to 1 for mostly colinear genomes,
but large for genomes with little long homology (e.g. the short genomes early in the
{ref}`single-origin simulation <sec_tools_simulation_single_origin>`), and if `p = 0` the
sampling never ends. So after `T` unsuccessful choices, fall back to finding every allowed
crossover, by the same rule (closest homology, and every path through a block) applied to the
whole genomes, and choose one with the same weights as the sampling: in proportion to
`1 / |D(b)|`, or uniformly if `b` is accepted with probability `|D(b)| / M`. This is still exact:
either way, the crossover is drawn from the same distribution over the allowed crossovers, and
there is no crossover only if none is allowed.

Greedy chains couldn't be used for the fall-back, as they allow fewer crossovers than the rule
above: a block that a long path passes through may have been put in a short chain by the greedy
choice. Applying the rule to the whole genomes means finding, for each block, the longest path
through it ({func}`~giglib.tools.homology.longest_paths`), measured as the stretch of `u` it spans
(including the gaps between blocks, so that what lies in a gap doesn't matter): from the earliest
start of a path ending at the block to the latest end of one continuing after it. Each can be found
in one pass along the links (forwards and backwards in `u`), as the links never go backwards in `u`.
{func}`~giglib.tools.recombination.allowed_crossovers` does this, but from homology found in mode
`"first_mrca"`, so would only be the fall-back if it found the closest homologues instead (which
costs about 1.5 times as much at 50 Mb, measured in {pr}`310`).

### Example: transposable elements

The aim is to avoid crossovers between copies of a TE, but allow gene conversion between them,
without the simulator recording which material is part of a TE. With `L` much longer than a TE,
and `g` at least as long as a TE (as in {ref}`sec_design_recombination_rules`):

- **A TE inserted in `u` only** (or in `v` only) has no allelic homologue. The closest homologues
  of its positions are in another copy of the TE elsewhere in `v`, giving a block about as long as
  the TE. That block can't link to the allelic blocks either side of it (it is far away in `v`), so
  every path through it is shorter than `L`, and crossovers there are not allowed. The allelic
  chain on either side links across the TE, as it is a gap of at most `g`, so crossovers nearby are
  still allowed.
- **A TE present in both `u` and `v` at the same place** (inserted in a common ancestor) is allelic:
  the closest homologue of each of its positions is the same position of the other copy, so it is
  part of the allelic chain, and crossovers within it are allowed, as they should be.

In the figure, a TE was inserted from `R` into `u` (at `u`'s 40-46) and into `v` (at `v`'s 70-76),
at different places:

```{code-cell}
:tags: [hide-input]

tables, u, v = two_genomes(
    [(0, 40, "P", 0), (40, 46, "R", 100), (46, 96, "P", 40)],
    [(0, 70, "P", 0), (70, 76, "R", 100), (76, 96, "P", 70)],
)
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
show(axes[0], tables, u, v, 20, [(L, 0.15, "w = L")], allowed=[20], title="b = 20: allowed")
show(axes[1], tables, u, v, 43, [(L, 0.15, "w = L")], rejected=[73], title="b = 43, in the TE: not allowed")
plt.show()
```

- **`b = 20`** is in the allelic block of `u`'s 0-40, which is longer than `L` on its own, so the
  crossover (with offset 0) is allowed in the first window.
- **`b = 43`** is in `u`'s TE, whose only block is with `v`'s TE (yellow, offset 30), 6 positions
  long. It can't link to the allelic blocks: from the block before it, the jump in `v` (30) is
  more than `g`, and the block after it starts *before* it in `v`. So the only path through it is
  the block itself, which ends within the window, more than `g` from its ends, so the crossover is
  not allowed. Meanwhile the allelic blocks either side of the TE link across it (a gap of 6 in
  `u`, at most `g`), so crossovers just outside the TE are allowed.

**Gene conversion** needs a different rule, not just a weaker one: it can use any block, without
a chain, but between TE copies it also needs homology that is *not* the closest. A position in a TE
that `u` and `v` share has its allelic copy as its closest homologue, so the closest homologues never
pair it with the other copies of the TE. Gene conversion between TE copies (non-allelic gene
conversion) therefore needs the remote homology of a tract (mode `"all"`, with `time_cutoff` to limit
the work), or the TE copies within `u` itself (`u == v`). The same sampling applies to it (choose a
tract, then find its homology) but without the chain test, and with its own rate, so both kinds of
event share the mechanism but not the rules ({issue}`186`).

(sec_design_recombination_sampling_cost)=

### What tracing costs

Finding the closest homologues of a window of `u` still means tracing **all of `v`**. Which
positions of `v` are homologous to the window isn't known in advance: usually they are near
`b + d`, but the offset `d` is the sum of all the differences in length before `b`, so can be
anything, and through a duplication or translocation they may be far away. So every lineage of
`v` is traced up until the window's lineages have met theirs. Going *down* instead, from the
ancestors of the window to `v`, isn't practical: the tables have no index of iedges by parent,
and an ancestor's descendants fan out to much of the population. Going up is cheap, as each
position has a single parent.

So sampling saves:

1. **`u`'s side:** a window, rather than every fragment of `u`'s genome.
2. **Depth:** tracing stops at the window's own MRCA, rather than going on until every position
   of both genomes has found homology (in mode `"first_mrca"`, back to the deepest MRCA anywhere
   along the genomes).
3. **The work after tracing:** blocks and paths are found for a window, not for the whole
   genomes.

But `v` is still traced in full, back to the window's MRCA, so the gain is likely to be a few
times, not orders of magnitude (experiment 4 measures it). To keep it so, `v`'s trace must be
**kept and reused**: by every window of `u` tested in the same meiosis (after each rejection, or
widening), and by every crossover between the same `u` and `v`, tracing `v` further back only if
a window needs an older MRCA. Otherwise each rejection would repeat the most expensive part.

**Removing the cost of tracing `v`** needs an index of `v`'s own ancestry: a map from positions of
its ancestors to its positions, which is what tracing `v` builds. The
{ref}`homology index <sec_design_homology_index>` is a way to keep such maps, for each genome to a
few kept ancestors, passed down at each birth (a child's map is its parents' maps composed with its
own iedges), rather than built by tracing. Then the homologues of `b` would be found by looking up
`b`'s position in its kept ancestor, and finding the positions of `v` with that ancestral position
by a binary search of `v`'s map: going down through `v`'s map, rather than through the graph. So
sampling and the homology index do different jobs: sampling avoids finding all the homology
between `u` and `v`, and the homology index avoids tracing `v`.

**A faster, but approximate, shortcut** would be to trace only a window of `v`, around a guess at
`b + d` (e.g. the offset at a nearby crossover). This would miss homologues outside the window, so
would change the rule, and could only be an option that says so.

**Choosing which genome is `v`.** As `v` is traced in full and `u` only in windows, the genome
that is cheaper to trace should be `v`. The cost depends on how many segments its lineages break
into (its iedges and those of its ancestors) more than on its length, but its length is a free
proxy, and a genome whose trace is already kept (e.g. from an earlier meiosis) is cheapest of all.
This is only allowed if it doesn't change the result, and swapping the roles does: chains are
measured by the stretch of `u` they span, so which crossovers are allowed depends a little on
which genome is `u` (where gaps differ in length between the genomes), and with weights
`1 / |D(b)|` so do their chances (e.g. in copy-number variants). So choosing the roles by length
would tie the distribution to the genomes' lengths: the roles are for the caller to choose. Parents in a
population usually have similar lengths, so the gain may be small, except where one has many more
rearrangements than the other.

### What it needs from giglib

- {meth}`~giglib.Tables.find_homology` finding the closest homologues in `v` of an interval of `u`
  only, stopping once each of its positions has found them (or reached a root, or `time_cutoff`).
  This is the interval version of "the homologous positions of a single position" in the
  {ref}`homology design note <sec_design_homology>`. To keep `v`'s trace between windows (see
  {ref}`sec_design_recombination_sampling_cost`), this would be an object that traces `v` once, and
  answers queries for windows of `u`, tracing further back only when needed, rather than a single
  call of {meth}`~giglib.Tables.find_homology`.
- The rest (the window, the paths, the rejection and the fall-back) belongs with the other
  crossover rules in {mod}`giglib.tools.recombination`. The fall-back, the rule applied to the
  whole genomes, would replace the current rule of
  {func}`~giglib.tools.recombination.allowed_crossovers`, so that simulators use one rule
  whether they sample or not.

### Experiments

1. **Exactness:** for every break of `u`, `D(b)` found by widening a window is the same as found by
   applying the same rule to the whole genomes. This tests the claims above, and can be a unit
   test.
2. **The change of rule:** how often the rule above differs from the current one (from homology
   found in mode `"first_mrca"`, and from greedy chains), and where.
3. **Window sizes:** the final `w` needed, against `L`, `g` and the lengths of duplications.
4. **Cost:** the time per crossover, and `p`, compared with the current method, as population size,
   genome length and depth grow, in the microsatellite and single-origin simulations. This
   includes the gain from keeping `v`'s trace, and from choosing the cheaper genome as `v` (by
   length, or by number of iedges) compared with choosing at random.
5. **Ectopic crossovers:** how often crossovers join paralogous rather than allelic positions,
   against `L`. Neither method can tell a long segmental duplication from allelic homology (both
   are long chains), so this is a question about `L`, not about sampling. It needs a way to label
   a pair of positions as allelic or paralogous in a simulation (e.g. from whether their MRCA is
   where their lineages split, or where a region was copied).

**Open questions:** whether to weight crossovers by `1 / |D(b)|` or uniformly (above: the exact,
uniform weights also let the roles of `u` and `v` be chosen for speed); whether,
where a break is in several long chains, the longest should be preferred (which would need the
window widened until the competing paths are resolved); and good values of `T`.

(sec_design_recombination_maps)=

## Recombination maps (e.g. centromeres)

**Status: Proposed; step 1 (below) implemented. Step 2 is proposed as map nodes
({ref}`below <sec_design_recombination_map_nodes>`).** Some rules apply to *regions*: e.g. crossovers
are suppressed within a centromere, though gene conversion is allowed there ({issue}`186`), and
crossover rates vary along a genome. Without a reference, a recombination map is an {ref}`inherited annotation
<sec_design_annotations>`: a rate on each break of the founders' genomes (e.g. uniform, with a
centromere at or near zero), inherited by descent. A centromere then stays cold however much its
tandem repeats expand or contract, and the answer to the question in {issue}`186`, of whether
suppression of recombination is inherited, is that it is. How maps are defined, inherited and
stored is in the {ref}`annotations design note <sec_design_annotations>`; this section is about using
them to place crossovers.

**Steps.** What matters most is that placing crossovers stays fast; finding all the homology
between two genomes is rare, so can be slower.

1. **A centromere, as a map with two breaks** (done, then replaced by step 2 for the centromere,
   {issue}`399`): rate zero within it, and uniform elsewhere,
   which is an excluded region (below), so needs no change to placing crossovers. Real centromeres
   are arrays of thousands of satellite repeats of about 150 to 200 bp (in humans, 171 bp
   alpha satellite, in higher-order repeats, in arrays of about 0.3 to 5 Mb), so the centromere is
   an array of repeat units, tracked in each genome like a microsatellite (an offset from a
   reference start, and a number of units), and excluded from crossovers.
   {meth}`~giglib.tools.simulation.microsatellites_forward.DTWF_microsatellite_sim.run_from_tree_sequence`
   puts it at a single position of the tree sequence, so msprime has, in effect, no recombination
   across it, and every founder has the same array, of copies of one unit of its own repeat
   ancestor; the arrays then vary in the forward generations. When crossovers are sampled
   (`sample_crossovers=True`), a break proposed in it is rejected before any tracing, so it is
   only traced if `max_tries` breaks are rejected in a row and the sampler falls back to
   `allowed_crossovers`. Its thousands of homologous units ({issue}`308`) only cost time when
   finding all the homology between two genomes, whose arrays pair unit by unit wherever their
   numbers of units differ, as `allowed_crossovers` does: in every meiosis when crossovers aren't
   sampled (the default), and in that fallback. Measured with arrays of 3,000 units of 171 bp
   that had drifted to 2,955 to 3,068 units (100 diploids, 10 Mb, 20 generations from msprime
   founders): sampling crossovers took the same time as without a centromere (2.1 ms per
   meiosis), and listing them 14% longer (1.04 rather than 0.91 s), as `first_mrca` mostly stops
   at allelic ancestors; but finding all the homology between two genomes took 8 times as long
   with `mode="closest_homologues"` (41 rather than 5 s) and 15 times with `mode="all"` (116
   rather than 7.7 s, with 9.7 rather than 0.66 million segments, mostly pairs of units).
2. **Maps on map nodes** (done for the centromere of the forward microsatellite simulator,
   {issue}`399`): piecewise constant maps, stored in the metadata of flagged nodes (e.g.
   the grand MRCA), and found by tracing each proposed break up to the nearest such node, rather
   than carried down to every genome ({ref}`below <sec_design_recombination_map_nodes>`). The
   excluded regions then become the parts of the map with rate zero.
3. **Maps that change during a simulation** (e.g. a hotspot that arises in one lineage): with map
   nodes, a change is a new map node, with the new map, on the node where the change arose. Only
   once a simulation needs them.

**Excluded regions are rate zero.** The `u_excluded` and `v_excluded` regions of
{func}`~giglib.tools.recombination.allowed_crossovers` are the special case of a map that is 0 in
the excluded regions and 1 elsewhere, so a map could replace them, giving one mechanism instead of
two. Choosing breaks in proportion to `u`'s rate (below) then never chooses a break in `u`'s
excluded regions, as checking them before tracing does now.

**Combining the two parents' rates.** A crossover between `b` in `u` and `b + d` in `v` has a rate
in each genome. The combined rate could be the lower of the two (so a region that is cold in
either parent stays cold), their mean, or one parent's. These agree where `u` and `v` have the same
rate at allelic breaks (e.g. a centromere in both), and differ only where their maps differ.

**Placing crossovers with a map.** With the current method, each allowed stretch is weighted by the
total of its combined rate, rather than by its number of breaks. With sampling
({ref}`sec_design_recombination_sampling`):

1. Choose the break `b` of `u` in proportion to `u`'s rate, rather than uniformly: e.g. by
   thinning, with `u`'s rate found by tracing (see {ref}`below <sec_design_recombination_map_nodes>`),
   or by inverting a cumulative map of `u`, if one is kept. A break with rate zero (e.g. in a
   centromere) is then never chosen.
2. Test it with the rule of {ref}`sec_design_recombination_sampling`, as before.
3. Accept it with a probability that takes `v`'s rate at `b + d` into account, according to how
   the two rates are combined (e.g. with probability `r_v / r_u`, if the combined rate is the
   lower of the two, and `r_v` is the lower).

Each crossover `(b, d)` is then chosen with probability proportional to its combined rate, times
the weight it would have without a map (`1 / |D(b)|`, or 1). The fall-back after `T` unsuccessful
choices uses the same weights, so is still exact.

**Open questions:**

- **Which combined rate** is the best default?
- **Duplicated hot regions:** the breaks within each copy of a duplicated region inherit its rates,
  so duplicating a hot region doubles its total rate. Is that wanted, or should the rate of copied
  material be shared among its copies?
- **The evolution of centromeres themselves:** centromeric arrays change mainly by unequal exchange
  and gene conversion, rather than meiotic crossovers. So a centromere could be cold for crossovers
  but allow gene conversion, at its own rate, as in the example of transposable elements above.

(sec_design_recombination_map_nodes)=

### Map nodes: rates found by tracing

**Status: Implemented in the tools** ({class}`~giglib.tools.recombination.RecombinationRates`,
{func}`~giglib.tools.recombination.flag_lineage_ends`), and used by the
{ref}`forward microsatellite simulator <sec_tools_simulation_microsatellites_forward>` for the rate
of its centromere ({issue}`399`); **proposed** for the rest (a method in the core, and
simplification keeping map nodes that aren't roots). Rather than give every genome a copy of its map, the map can be stored once,
on an ancestor, and the rate at a break found by tracing the break up to that ancestor, as
{meth}`~giglib.Graph.allele_at` finds an allele by tracing up to the nearest mutation.

**Map nodes.** A node with a flag (here called a *map node*) carries a recombination map in its
metadata. A proposed break is traced up until it reaches a map node with a map, and its rate is
looked up in that node's map, at the break it has been traced to. A map node with no map only
marks a node where lineages can end (below). For example:

- **Lineage ends:** every node with positions that have no parent (a root, or a node that is a
  root for only part of its genome, e.g. the msprime roots of founders from a tree sequence, or
  nodes with inserted positions) is a map node, most with no map, so lineages that end there
  have the default rate. The simulator flags them all when it makes the founders (e.g. when
  converting a tree sequence), in one pass over the iedges
  ({func}`~giglib.tools.recombination.flag_lineage_ends`); a GIG that is continued already has
  them. A lineage that ends at a node that isn't a map node raises an error, which catches e.g.
  flags lost by simplification or by an edit.
- **Repeat ancestors:** the repeat units of a centromeric array trace to the array's own repeat
  ancestor (or, from identical founders, to one unit of the grand MRCA), which is a root. Giving
  that unit a rate in the root's map gives every unit that rate, however much the array expands
  or contracts: suppression of recombination is inherited, as above. This is how the forward
  microsatellite simulator gives its centromere a rate (`centromere_recombination_rate`, 0 by
  default), in place of excluding it from crossovers. In real genomes, recombination is also
  suppressed around the centromere, over megabases of pericentromeric sequence beyond the array
  itself. The simulator doesn't model that, but could: from identical founders the centromere's
  map is on the grand MRCA, which covers the whole genome, so the map could give the flanks a
  gradient of rates as well as the array its own rate. From a tree sequence, the flanks trace
  to msprime's roots instead (the repeat ancestor covers only one unit), so each of those roots
  would need a map for the part of the flanks it covers. Rules that only allow crossovers in
  long chains of homology (e.g. `min_chain_length`) can also reduce crossovers next to the
  array, where the homology is fragmented, but that is a side effect, not a model of the
  suppression.
- **Hotspots in copied elements:** in many mammals, including humans, crossovers cluster at
  hotspots where the protein PRDM9 binds a DNA motif, and many copies of such a motif are in
  repeated elements (e.g. the THE1A and THE1B retrotransposons in humans; Myers et al. 2008). The
  copies of a TE family trace to its repeat ancestor, so a map node there, with a high rate at the
  motif, makes every copy a hotspot, wherever it has been inserted. Two things aren't simply
  inherited, though. Hotspots erode, as biased gene conversion at a hotspot tends to replace the
  motif, so a copy whose motif is lost (e.g. by a mutation) needs a new map node, or a rule that
  reads the allele at the motif. And PRDM9 evolves fast, with different alleles binding different
  motifs, so whether a motif is hot depends on the individual's PRDM9 allele, which tracing can't
  give: that needs a rule applied when the rate is used, e.g. a map for each allele.
- **Changes:** a map that changes in one lineage (e.g. a new hotspot, step 3) is a new map node
  where it arose, with the new map, which overrides the older one for its descendants.
- **Checkpoints:** a long simulation can make (say) every hundredth generation map nodes, so that
  no trace goes further back than that. Their maps are worked out by tracing, so give the same
  rates as tracing further: a cache, of the kind allowed by {ref}`sec_design_performance`.

A map node's map covers the whole of its genome, so a trace can always stop at the first map node
with a map that it reaches: allowing a map to cover only part of a genome ("not known here, keep going") would
leave the length of a trace unbounded. As the map belongs to a node, not to positions,
simplification never needs to edit it.

**The flag** would be a core flag, `giglib.NODE_HAS_RECOMBINATION_RATE`, bit 10 (1024) of the node
flags, the first of the bits 10-15 used by the core of _giglib_ (see the rules for node flags
in {ref}`sec_usage_consistency`). Storing a rate on an ancestor, inherited by descent, and looking
it up by tracing, are mechanism rather than policy, like mutations and
{meth}`~giglib.Graph.allele_at`: the core could have a method such as
`gig.recombination_rate_at(u, position, chromosome=...)`, giving the rate of a base (and so of
the break after it, below). What stays in the tools, as a simulator's policy, is how the rates are
used: thinning, and combining the two parents' rates. As a core flag, these nodes can be kept by {meth}`~giglib.Tables.simplify` by default,
as samples are, rather than only when the caller remembers to ask ({issue}`244`, and see
{issue}`353`); dropping them would silently lose the maps. A bit in 10-15 also can't arrive with a
tree sequence from another program, as bits 16-31 can, since flags are copied unchanged when
converting.

Mutation rates could later work in the same way, with a second flag (e.g.
`NODE_HAS_MUTATION_RATE`, bit 11) and a `"mutation_rate"` key, looked up in the same way, as both
are rates of bases (below), but rates that depend on context (e.g. CpG sites)
or on the kind of mutation need more than a map. Each kind has its own flag, rather than one flag
for "has rates", because a trace for one kind must stop at the first node with that kind, and pass
straight through nodes that only have others.

**The metadata.** A map node's metadata has a `"recombination_rate"`: a list with one entry for each
chromosome of the node (named after _msprime_'s `recombination_rate` argument, which also takes a
number or a `RateMap`), indexed by chromosome ID (a list rather than a dict, so the metadata can be
written as JSON, whose keys are strings). This relies on chromosome IDs being non-negative,
which _giglib_ requires ({issue}`382`). Each entry is
either

- a number: a single rate, for every break of that chromosome (e.g. 0 for the single chromosome of
  a repeat ancestor), or
- a map, laid out as in _msprime_'s
  [`RateMap`](https://tskit.dev/msprime/docs/stable/api.html#msprime.RateMap): a `"position"` list
  one longer than its `"rate"` list, with `rate[i]` applying to the breaks from `position[i]` up
  to `position[i + 1]`, and positions running from 0 to the length of the chromosome. `RateMap`
  is intended to move into _tskit_, so a simulator could then turn an entry into a `RateMap` (and
  back) without depending on _msprime_.

For example, `{"recombination_rate": [0]}` for a repeat ancestor, `{"recombination_rate": [1e-8]}`
for a grand MRCA with one chromosome and a uniform rate, or, for a node with two chromosomes, whose
chromosome 0 has a cold region from 4000 to 4300, and whose chromosome 1 has a uniform rate,

```json
{"recombination_rate": [
    {"position": [0, 4000, 4300, 10000], "rate": [1e-8, 0, 1e-8]},
    1e-8
]}
```

**A map node with no map** (no `"recombination_rate"` key in its metadata, which may hold other
things) doesn't stop a trace: a trace passes through it, and if the lineage ends there, without
reaching a map node with a map, the break has the simulator's default rate (e.g. its
`recombination_rate` argument, or 1 for relative rates). So lineage ends need only the flag, and a
map is only stored where rates vary. (If it did stop a trace, a flagged root for part of its
genome would hide the maps of the nodes above it elsewhere, e.g. the msprime root at the
centromere's position, below the centromere's repeat ancestor.) Only a missing key means the default: a key whose value is malformed
raises an error, so that a mistake isn't silently replaced by the default. The default is a
setting of the simulator, like its mutation rates, rather than something stored in the GIG
(_giglib_'s core doesn't model recombination). A simulator that needs to resume a run with the same
settings can record them itself, e.g. under its own key in the top-level metadata.

There is no shortcut for "the same rate on every chromosome": an entry applied to the wrong
chromosome would give wrong rates without any error. Most map nodes, such as repeat ancestors and
the grand MRCA of a single-chromosome simulation, have one chromosome, so need one entry. A trace
that reaches a chromosome with no entry raises an error, which shows when a map node needs more
(this can't easily be checked in advance, as the chromosomes of a root are only known from the
iedges below it).

Positions are in the map node's own coordinates. A trace ends at a break *and a chromosome* of the
map node, so moves between chromosomes need nothing special: material translocated from the map
node's chromosome 1 onto a descendant's chromosome 0 keeps the rates of chromosome 1, wherever it
now is. Moves, inversions and changes of length are all handled by the tracing, so the map never
needs to know about them. A simulator can keep the few map nodes' maps as arrays, to look up rates
quickly (e.g. with `np.searchsorted`), and use the metadata as the lasting record, which is saved,
simplified and resumed from. The metadata has no schema for now, and could later have one, as in
_tskit_.

**Regions of rate zero, and the two ways of placing a crossover.** Sampling
({func}`~giglib.tools.recombination.sample_crossover`) checks a proposed break's rate before its
homology, so a break in a region of rate zero (e.g. a centromere) costs one trace. Choosing from
all the allowed crossovers ({func}`~giglib.tools.recombination.allowed_crossovers`, "listing")
instead finds all the homology first, which can be very costly in a repeat array: from identical
founders, every unit of a centromere is homologous to every unit of the other genome's, and in a
test with a 400-unit centromere (1 Mb, 10 diploids) listing took about 100 s per generation,
against 0.02 s for sampling. So with `rates`, listing only finds homology for the stretches of `u`
between breaks of rate zero, and a chain of homology is measured within such a stretch, so is cut
by a region of rate zero. That changes which breaks are allowed only next to such a region (within
`min_chain_length`), where a chain is long enough only by running through it: arguably not
evidence of homology for crossing over, as nothing in the region can recombine. Sampling measures
chains through such regions by default, which needs no more tracing, so the two can differ there;
with `chains_cut_by_zero_rate=True` (intended only for testing) it cuts them too (tracing the rates within `min_chain_length`
of an accepted break), and allows exactly the same breaks as listing, which is how listing, with
the rates found in full, serves as an exact reference in tests. Where a region has a small but
non-zero rate, its homology can't be skipped, so listing still pays for it (about 130 s per
generation in the same test, at a rate of 0.1): with a centromere of non-zero rate, only sampling
is practical, and is what needs testing at scale.

**The rate of a break is the rate of the base before it.** A crossover happens at a break, between
positions `b - 1` and `b`, but its rate is taken to be the rate of the base `b - 1`, found by
tracing that one position. Treating base `i` as the interval `[i, i + 1)`, this is the map's rate
on `[b - 1, b)`, so it matches the layout of a `RateMap`. Every position has an inherited rate, so
every break has one too, including a break at the junction of a translocation or deletion, where
`b - 1` and `b` come from places that aren't adjacent in any ancestor: such a *new adjacency* (see
{ref}`sec_design_annotations_breaks`) needs no special rule, and nothing has to detect it. As the
rate depends only on where one position traces to in a map node, which simplification keeps, it is
the same before and after simplifying. The costs are small:

- **A shift of one base through inversions.** Inside an inverted region, the base before a break
  is the base *after* the corresponding break in the parent, so the edge of a hotspot or a
  centromere moves by one base each time an inversion carries it: negligible for maps whose runs
  of constant rate are long.
- **Junctions take the rate on their left.** A junction just to the right of a centromere is cold,
  and one just to its left is not. This is arbitrary, but so would any other rule be (e.g. the
  lower of the two rates), and it is simple and deterministic.
- **The ends.** Break 0, before the first base, and the break after the last base are not
  crossovers, so are never proposed.

**Sampling by thinning.** Breaks of `u` are proposed uniformly, at a rate `r_max` that is at least
the highest rate in any map, and each is accepted with probability `r(b) / r_max`, where `r(b)` is
its rate, found by tracing. This is exact: it gives the right number of crossovers, and puts them
in the right places, without ever adding up `u`'s map, which differs between genomes, as
duplications and deletions change how much of each region a genome has. The rate is checked
before the rule of {ref}`sec_design_recombination_sampling`, as it needs only `u`, so a rejected
break costs one trace, and no search for homology. Where a cheap upper bound `B(b)` on `r(b)` is
known for a region of `u` (e.g. zero in a centromere whose place the simulator already knows),
breaks can be proposed in that region at rate `B(b)` rather than `r_max`, and accepted with
probability `r(b) / B(b)`: the bound must be used for both, or breaks in regions with different
bounds would be accepted at the wrong relative rates. A zero bound proposes no breaks, so breaks
known to be cold are never traced, as now.

Where `u` and `v` have no map node below their MRCA, their homologous breaks trace to the same
break of the same map node, so have the same rate, and the question of combining their rates
(above) only arises where their lineages have different maps.

**Open questions:**

- **The cost of tracing.** Each proposal traces to the nearest map node, which may be many
  generations further back than `u`'s MRCA with `v`. How long do traces take, and how often should
  checkpoints be made? In a prototype (not merged), with the map on the grand MRCA of the
  microsatellite simulator (1 Mb, 50 diploids, 30 generations from identical founders,
  simplified fully every 10), an accepted proposal cost nothing extra, as the homology search
  traces `u` to its root anyway and reuses that trace: about 0.6 ms per meiosis with no map, a
  uniform map, or a map with a cold tenth of the genome. So uniform rates can stay the default,
  needing no map node, and maps without hotspots are cheap. The trace is shared: the rate is
  found by tracing `u`, and the homology search for an accepted break reuses that trace (through
  the cache of `Tables._lineage`), tracing only `v`. A map node is usually older than `u`'s MRCA
  with `v`, but needn't be (e.g. a change in one lineage), and for now the rate trace always goes
  to the end of `u`'s lineage. Since the acceptance threshold is drawn before tracing, a
  rejection could instead be decided at the first map node with a map, without tracing further
  (and an acceptance carry on from there): this saves nothing while maps are only on lineage
  ends, so is left until maps are put on younger nodes.
- **The acceptance rate** is the mean rate divided by `r_max`: nearly one for a centromere, but
  small for maps with hotspots (e.g. 100 times the background rate), each rejected proposal
  costing a trace. In the same prototype, with 1% of the genome at 100 times the background rate
  (acceptance about 2%), each crossover took about 47 proposals, and 17% of crossovers fell back
  to listing every allowed crossover after `max_tries` (100): about 10 times as long as uniform
  (6.7 ms per meiosis). Not counting rejections by rate towards `max_tries` avoids the fall-backs
  but not the traces. A coarser bound (e.g. the highest rate in each large region of the map
  node's map, mapped to `u`) could help, or proposing from a mixture of the uniform distribution
  and the map node's own map (placed in `u` by the same guess as for homology), accepting with
  the matching probability, which stays exact as the uniform part bounds the ratio.
- **The fall-back, weighted by rate**, traces every run of `u`'s allowed breaks that reaches the
  map node through the same iedges: in the prototype, 3 to 4 times as long as listing them
  uniformly (17 to 21 rather than 4.6 ms per meiosis).
- **What if no map node is reached** (e.g. a root that isn't one)? Settled: every lineage end is
  flagged when the founders are made (above), and simplification keeps every node where a
  lineage ends (as _tskit_'s `keep_input_roots=True` does), with its flags and metadata, and
  doesn't give it a parent, so a lineage that ends at a node that isn't a map node raises an
  error, as a sign of a bug, rather than quietly using the default. So for now, with maps only
  on lineage ends, simplification needs no option to keep map nodes. A map on a node that isn't
  a lineage end (e.g. a change in one lineage, or a checkpoint) would need one: a kept node's
  map is in its own coordinates, so simplification must keep the node itself, not bypass it.

(sec_design_recombination_colinear)=

### A restricted case: crossovers only where genomes are colinear

If the map is zero within, and next to, every region whose structure varies between genomes,
crossovers only happen where all genomes are colinear. Every crossover is then at a position that
all genomes share, so a single shared coordinate (e.g. the founding reference's) is enough to
describe where it happened, and **the genealogy doesn't depend on the structural variants**. So it
can be simulated *backward* in time, e.g. with msprime, in the shared coordinate, and the structural
variants laid on its branches afterwards. This is what
[MSpangenome](https://github.com/inrae/MSpangepop) does: a tskit genealogy, plus deviations from it.

This is wider than the case of indels that fit in an alignment (see
{ref}`backward-time simulators <sec_tools_simulation>`): inversions, duplications and copies of TEs
can all be laid on a backward genealogy, as long as no crossover happens within or next to them.
But it leaves out the interactions that make structural variation interesting for recombination:
crossovers within heterozygous inversions, unequal crossing-over, and ectopic exchange between
copies of a TE, which need forward simulation. And for rearrangements between chromosomes (e.g. a
translocation), crossovers in colinear regions near them can still give unbalanced products, which a
backward overlay ignores, so it is only an approximation there.

So it is a useful restricted test case:

- **A generator of large graphs:** a backward simulator in this case can make graphs of tens of
  thousands of genomes, with realistic structural variation, quickly, e.g. to test building and
  querying the {ref}`homology index <sec_design_homology_index>` at scale.
- **A check on forward simulators:** a forward simulation with a map that is zero within structural
  variants should agree, statistically, with the backward one (e.g. in the frequencies of structural
  variants, and how far linkage extends).

## Some cases

| Case | Homology between `u` and `v` | Effect |
|---|---|---|
| Microsatellites, centromeric repeats that change length | Many small shifts | Allelic chains stay long; crossovers are unaffected |
| TE copies at different places | Short blocks, far off the diagonal | No crossovers between copies, if `L` is longer than the longest copy (e.g. about 20 kb for LTR retrotransposons, see {ref}`sec_design_finding_homology`); gene conversion allowed |
| Large segmental duplications | Long paralogous blocks | Non-allelic crossovers possible, if `L` allows them (e.g. at a lower rate) |
| Copy-number variants (e.g. tandem copies) | A grid of parallel blocks; the allelic pairing of copies is ambiguous | Allelic crossovers through one pairing; unequal crossovers (other pairings) change copy number |
| Heterozygous inversion | A reversed block | Breaks the chain if longer than `g` in either genome (otherwise the chain can continue past it); crossovers within it are excluded either way, by requiring the same orientation as the allelic chain |
| Large heterozygous insertion or deletion | A step longer than `g` | Breaks the chain, so fewer crossovers nearby |
| Different chromosome numbers (e.g. after a fusion) | One chromosome's chain continues on two chromosomes of the other | Crossovers within each part of the chain; the rule for linking blocks across chromosomes needs deciding |
| A centromere (or other region where crossovers are suppressed) | Allelic chains through it, as elsewhere | Crossovers suppressed by an annotation inherited from the founders; gene conversion allowed |
| Bacterial genomes of very different sizes | Local blocks, possibly few long chains | Recombination is mostly gene conversion (replacing a homologous tract), so needs only blocks |

## Open questions

- **Separate models for each kind of event:** the mechanism could yield candidate pairs of
  homologous regions, from which a simulator chooses crossovers, gene conversions or non-allelic
  events, each with its own rules for tracts and products.
- **Thresholds or rates:** fixed `L` and `g`, or rates that depend smoothly on chain length, gap
  sizes and TMRCA? What are sensible defaults?
- **The ends of chains:** how much homology is needed either side of a crossover?
- **Choosing among overlapping chains** near tandem duplications and CNVs: is "most homology" the
  right choice, should one of the equally good pairings be chosen at random, and does it need a
  dynamic programming in practice?
- **Unequal crossovers:** at what rate, and between which copies (e.g. only those within some
  distance of the allelic chain)?
- **Inversions:** suppress crossovers within heterozygous inversions (as now), or model them?
