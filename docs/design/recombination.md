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

**Status: Proposed; parts implemented** in {ref}`giglib.tools.recombination <sec_tools_recombination>`
(placing crossovers by sampling, and recombination maps on map nodes). How simulators can use
homology (see the {ref}`homology design note <sec_design_homology>`) to restrict recombination in
plausible ways. The rules here are simulator approximations, to be tested
({issue}`202`), and are *policy* for each simulator to choose, built on the *mechanism* that
_giglib_ provides. Related: {issue}`121` (transposable element simulations), {issue}`83` (stopping
"weird" crossovers), {issue}`186` (gene conversion versus crossovers), {issue}`102` and {issue}`86`
(faster breakpoints). Recombination is one of the processes of a simulator (see
{ref}`sec_design_simulators`), but has a note of its own, as it depends on the details of
homology.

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

**Status: Implemented** by stabbing ({issue}`102`); the window design below is **Superseded**,
kept as the exact alternative. Rather than tracing a window of `u` against the whole of `v`, as
below,
{func}`~giglib.tools.recombination.sample_crossover` *stabs* a proposed break with
{meth}`~giglib.Tables.find_homology_block`, which searches for its homologue locally, from a guess
in `v` ({ref}`sec_design_finding_homology_search`), and walks along the chain of blocks from
there ({ref}`below <sec_design_recombination_stabbing>`).
Each proposal is local in both genomes, so its cost doesn't grow with their length (though if
`max_tries` proposals are rejected, e.g. when most of `u` is excluded, it falls back to listing every
allowed crossover, which does). But it follows the chain the guess starts on, rather than finding
every offset `D(b)` of a break, so it differs from the rule below where a region of `u` has several
copies in `v`, and can even use a copy that the current rule wouldn't allow, through an older
ancestor than the region's allelic copy (this didn't happen in simulations with many duplications).
How to place a crossover by the rules above without finding all the homology
between the two genomes, which takes most of the time of the simulators that place crossovers by
homology (see the comparison with _tskit_ in the
[evaluation findings](https://github.com/hyanwong/giglib/blob/main/evaluation/README.md)).
Experiments are needed to decide whether it works (listed at the end).

**Listing.** {func}`~giglib.tools.recombination.allowed_crossovers` finds the homology
between the whole of `u` and the whole of `v` (in mode `"first_mrca"`), and lists every allowed
*crossover*: a pair `(b, d)` of a break `b` of `u` (between its positions `b - 1` and `b`) and an
offset `d`, such that both positions are in a block through which a chain at least `L` long passes
(the longest path through it, see below), in the same orientation, with map `x → x + d`. The break
in `v` is then at `b + d`.
{func}`~giglib.tools.recombination.random_crossover` chooses a break `b` uniformly, or in
proportion to `u`'s rate if there is a map (below), and then one of its allowed offsets
uniformly, so each crossover `(b, d)` has a chance proportional to `1 / |D(b)|` (see "The
distribution", below). Its cost grows with the lengths of both
genomes, and with the depth of the graph, however few crossovers are needed, so it is now the
exact reference for tests, and the fall-back of sampling, rather than the simulators' default.

**The idea.** Choose a break `b` of `u` first, then find out whether a crossover is allowed there,
by looking only at the homology near `b`, and choose again if not (rejection sampling). The
difficulty is that "near" has no fixed size: whether `b` is in a chain at least `L` long depends
on how far the chain through it extends, and in principle on the gaps along it. The method below
avoids fixing a window: it widens the window until the answer is known, and is defined so that
the answer does not depend on the window.

(sec_design_recombination_stabbing)=

### Stabbing, as implemented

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
4. **Stabs in both genomes** (`sample_crossover`, below): each stab is a search from a guess
   ({ref}`sec_design_finding_homology_search`), so the cost is local in both genomes (about 1 ms per meiosis at 50 Mb, whatever the
   genomes' lengths).

**The algorithm:**

1. **Propose** a break `b` of `u` (between its positions `b - 1` and `b`) uniformly, and reject it
   straight away, before any tracing, if either position is excluded (e.g. in a microsatellite or
   a centromere).
2. **Stab** it: {meth}`~giglib.Tables.find_homology_block` finds the block of homology containing
   `b`, searching from a guess in `v` in proportion to the genomes' lengths ({ref}`sec_design_finding_homology_search`).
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
   microsatellite than `v`), and stretches with no homology (e.g. an insertion in `u`, or a
   deletion in `v`): when a stab finds nothing, `find_homology_block(..., return_empty_stretch=True)` also gives
   the stretch of `u` in which a search from the same offset would make the same choices, so
   would find nothing either, and the walk moves past all of it in one stab. As more than one
   block can come next, and the first found may lead nowhere when another leads further, this is a
   depth-first search, following each block at most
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

import matplotlib.pyplot as plt

import giglib as gigl
from giglib.tools import recombination, viz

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
        found = self.tables.find_homology_block(u, v, position, **kwargs)
        # (with return_empty_stretch, the block comes with the stretch where nothing would be found)
        block = found[0] if kwargs.get("return_empty_stretch") else found
        self.stabs.append((position, kwargs["guess"], block))
        return found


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

Almost every proposed break was accepted (1.02 proposals per crossover). Before chains were
measured by their span, and the walk stabbed at the far end of a gap first ({pr}`350`), it took
twice as many stabs (33 at 20 kb, 180 at 100 kb), about half of them to step past paralogous
repeat units one at a time, and 2.5 times as long. Before {pr}`324`, the walk
ended at the first block that wasn't colinear, usually a paralogous repeat unit within a
microsatellite, so long chains were rarely found: 20 kb took 3.4 proposals per crossover, and 100 kb
took 47, falling back to listing in 31% of crossovers (0.4 s each). A longer chain still rejects
more breaks where chains are broken by large insertions (e.g. TEs present in only one genome),
which means more proposals, and more often the fall-back. Each walk that reaches such an insertion
in `u`, if longer than `max_gap` (or a deletion in `v`), used to stab every position of the gap,
finding nothing at each: in simulations of transposable elements (`evaluation/te_simulators.py`),
70% of stabs found nothing by generation 40 ({issue}`429`). Skipping each such stretch in one stab
({pr}`430`) chose the same breaks, and made placing a crossover about 2.5 times as fast by generation
60, with no change in genomes from msprime, which have no long insertions.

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
  guess, rather than one chosen uniformly. Each break is equally likely in both, so only the choice
  among its offsets differs.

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
   between the last two guesses ({ref}`sec_design_finding_homology_search`), or the exact search without a guess (which traces all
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

**Experiments:**

1. **Walking along the chain** (done, {pr}`314`): about 1 ms per meiosis; every sampled crossover
   allowed by `allowed_crossovers` (1,600 crossovers).
2. **The distribution of crossovers** (to do): sampled breaks against the uniform distribution over
   allowed breaks, and how often searches give up (see above).
3. **The cost of a longer chain** (done, {pr}`324`, `evaluation/chain_length.py`): in proportion to
   `min_chain_length`, about 0.85 stabs per kb since {pr}`350` (1.7 before; see above); about 60%
   of the blocks walked end at recombination breakpoints, so crossing same-offset blocks in one
   step would save most of the rest.

### A rule that only depends on the homology near a break

The rest of this section is the window design: **Superseded** by stabbing, and kept as the exact
alternative.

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
2. If `b` is in a region of `u` excluded from crossovers, choose again (from step 1), *before*
   any homology is searched for. With a map, this is a break of rate zero, which costs one trace
   to find its rate (see {ref}`sec_design_recombination_maps`); a region given as excluded
   (`u_excluded`) costs none.
3. Find the offsets `D(b)` for which `(b, d)` is allowed, as above, which also checks that
   `b + d` is outside the excluded regions of `v` (this needs the offset, so can only be checked
   after tracing).
4. If `D(b)` is empty, choose again (from step 1). Otherwise choose `d` from `D(b)`, and cross over
   between `b` in `u` and `b + d` in `v`.

**The distribution.** The chance of each crossover `(b, d)` is then proportional to `1 / |D(b)|`:
each break of `u` is equally likely (or in proportion to its rate), however many offsets it has.
**Decided** for listing too ({func}`~giglib.tools.recombination.random_crossover`), which
before gave every allowed crossover `(b, d)` the same chance, making a break more likely the more
copies of its region `v` has (in copy-number variants and long segmental duplications). A
crossover happens at a place in `u`, so the number of copies in `v` shouldn't make it more
likely. Stabbing has the same chance for each break, but takes the offset its search finds,
rather than choosing one uniformly (see {ref}`sec_design_recombination_stabbing`). With weights
`1 / |D(b)|`,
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
whole genomes, and choose one with the same weights as the sampling, in proportion to
`1 / |D(b)|` (as {func}`~giglib.tools.recombination.random_crossover` does). This is still exact:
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

**Open questions:** whether,
where a break is in several long chains, the longest should be preferred (which would need the
window widened until the competing paths are resolved); and good values of `T`.

(sec_design_recombination_maps)=

## Recombination maps (e.g. centromeres)

**Status: Implemented in the tools:** step 1 (below), and step 2 as map nodes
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
   {issue}`399`; the measurements below are of this step): rate zero within it, and uniform
   elsewhere, which is an excluded region (below), so needs no change to placing crossovers. Real centromeres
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
   numbers of units differ, as `allowed_crossovers` does: in every meiosis when crossovers weren't
   sampled (then the default), and in that fallback. Measured with arrays of 3,000 units of 171 bp
   that had drifted to 2,955 to 3,068 units (100 diploids, 10 Mb, 20 generations from msprime
   founders): sampling crossovers took the same time as without a centromere (2.1 ms per
   meiosis), and listing them 14% longer (1.04 rather than 0.91 s), as `first_mrca` mostly stops
   at allelic ancestors; but finding all the homology between two genomes took 8 times as long
   with `mode="closest_homologues"` (41 rather than 5 s) and 15 times with `mode="all"` (116
   rather than 7.7 s, with 9.7 rather than 0.66 million segments, mostly pairs of units).
2. **Maps on map nodes** (done for the centromere of the forward microsatellite simulator,
   {issue}`399`): piecewise constant maps, stored in the metadata of flagged nodes (e.g.
   the default homology root), and found by tracing each proposed break up to the nearest such node, rather
   than carried down to every genome ({ref}`below <sec_design_recombination_map_nodes>`). The
   excluded regions then become the parts of the map with rate zero.
3. **Maps that change during a simulation** (e.g. a hotspot that arises in one lineage): with map
   nodes, a change is a new map node, with the new map, on the node where the change arose. Only
   once a simulation needs them.

**Excluded regions are rate zero.** The `u_excluded` and `v_excluded` regions of
{func}`~giglib.tools.recombination.allowed_crossovers` are the special case of a map that is 0 in
the excluded regions and 1 elsewhere, so a map can replace them, giving one mechanism instead of
two; the forward microsatellite simulator now uses a map for its centromere, and no excluded
regions. Choosing breaks in proportion to `u`'s rate (below) never chooses a break in `u`'s
regions of rate zero.

**Combining the two parents' rates.** A crossover between `b` in `u` and `b + d` in `v` has a rate
in each genome. The combined rate could be the lower of the two (so a region that is cold in
either parent stays cold), their mean, or one parent's. These agree where `u` and `v` have the same
rate at allelic breaks (e.g. a centromere in both), and differ only where their maps differ.

**Placing crossovers with a map.** When listing, each allowed stretch is weighted by the
total of its rate, rather than by its number of breaks. With sampling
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
the weight it would have without a map (`1 / |D(b)|`). The fall-back after `T` unsuccessful
choices uses the same weights, so is still exact. **As implemented**, only `u`'s rate is used
(steps 1 and 2, with no step 3), so the combined rate is `u`'s: this is the same wherever the two
genomes' maps agree, as they do while maps are only on lineage ends that both share.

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
  ancestor (or, from identical founders, to one unit of the default homology root), which is a root. Giving
  that unit a rate in the root's map gives every unit that rate, however much the array expands
  or contracts: suppression of recombination is inherited, as above. This is how the forward
  microsatellite simulator gives its centromere a rate (`centromere_recombination_rate`, 0 by
  default), in place of excluding it from crossovers. In real genomes, recombination is also
  suppressed around the centromere, over megabases of pericentromeric sequence beyond the array
  itself. The simulator doesn't model that, but could: from identical founders the centromere's
  map is on the default homology root, which covers the whole genome, so the map could give the flanks a
  gradient of rates as well as the array its own rate. From a tree sequence, the flanks trace
  to msprime's roots instead (the repeat ancestor covers only one unit), so each of those roots
  would need a map for the part of the flanks it covers. Rules that only allow crossovers in
  long chains of homology (e.g. `min_chain_length`) can also reduce crossovers next to the
  array, where the homology is fragmented, but that is a side effect, not a model of the
  suppression.
- **Hotspots in copied elements:** in many mammals, including humans, crossovers cluster at
  hotspots where the protein PRDM9 binds a DNA motif, and many copies of such a motif are in
  repeated elements (e.g. the THE1A and THE1B retrotransposons in humans; {cite:t}`myers2008common`). The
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

**The flag** is a core flag, `giglib.NODE_HAS_RECOMBINATION_RATE`, bit 10 (1024) of the node
flags, the first of the bits 10-15 used by the core of _giglib_ (see the rules for node flags
in {ref}`sec_usage_consistency`). Storing a rate on an ancestor, inherited by descent, and looking
it up by tracing, are mechanism rather than policy, like mutations and
{meth}`~giglib.Graph.allele_at`: the core could have a method such as
`gig.recombination_rate_at(u, position, chromosome=...)`, giving the rate of a base (and so of
the break after it, below). What stays in the tools, as a simulator's policy, is how the rates are
used: thinning, and combining the two parents' rates. As a core flag, these nodes could be kept
by {meth}`~giglib.Tables.simplify` by default, as samples are, rather than only when the caller
remembers to ask ({issue}`244`, and see {issue}`353`), so that maps could go on nodes that aren't
lineage ends; for now, maps are only on lineage ends, which simplification keeps anyway. A bit in 10-15 also can't arrive with a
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
for a default homology root with one chromosome and a uniform rate, or, for a node with two chromosomes, whose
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
the default homology root of a single-chromosome simulation, have one chromosome, so need one entry. A trace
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
known to be cold are never traced (as `u_excluded` does). Such bounds aren't implemented: every
proposal is traced.

**Why rejection sampling works here.** Every break has a rate, so every proposal is eligible, and
the fraction accepted is the mean rate divided by `r_max`: nearly one for a uniform map, or one
with a cold centromere, so rejections are rare and cheap. This is unlike choosing which of a set of
sparse features mutates (see {ref}`sec_design_simulators`), where most uniformly proposed
positions are in no feature at all. It works less well for maps with strong hotspots, where the
acceptance rate falls (below).

Where `u` and `v` have no map node below their MRCA, their homologous breaks trace to the same
break of the same map node, so have the same rate, and the question of combining their rates
(above) only arises where their lineages have different maps.

**Open questions:**

- **The cost of tracing.** Each proposal traces to the nearest map node, which may be many
  generations further back than `u`'s MRCA with `v`. How long do traces take, and how often should
  checkpoints be made? In a prototype (not merged), with the map on the default homology root of the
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
| A centromere (or other region where crossovers are suppressed) | Allelic chains through it, as elsewhere | Crossovers suppressed by a map inherited from its repeat ancestor (or the founders); gene conversion allowed |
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
