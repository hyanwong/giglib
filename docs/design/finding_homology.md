(sec_design_finding_homology)=

# Finding homology quickly

**Status: Proposed**, except searching from a guess, and blocks from the spans of lineages, which
are **Implemented** ({meth}`~giglib.Tables.find_homology_block` and {meth}`~giglib.Tables.lineage`,
after a prototype in {pr}`305`). Ideas for finding what is homologous to a position or window of one genome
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
- **Allelic homology is easy to see:** in a dot plot (see {func}`~giglib.tools.homology.plot`) it is
  a line near the diagonal, continuous except at indels and rearrangements. So where to look in `v`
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

## Experiments

1. **Stepping:** for random positions `x`, starting from the proportional guess, and from the true
   offset plus or minus a few kb: how often it finds the same position as mode
   `"closest_homologues_of_u"`, how many steps it takes, the number of nodes on each lineage (which
   shows how much caching, or the index, would save), and its time, against tracing a window of
   `u` (seconds at 50 Mb, as all of `v` is traced). Also the lengths of the blocks found.
2. **Bisection:** the same, where stepping fails.
3. **Walking along the chain, or windows in both genomes:** the time to decide whether a crossover
   is allowed at a break, and how often it differs from the exact rule.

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
