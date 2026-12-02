(sec_design_simplification)=

# Simplification

**Status: Implemented** ({pr}`241`). {meth}`~giglib.Tables.simplify` keeps the branch points of
the position tree, region by region, with the algorithm below, and the ends of lineages. Options
to keep more nodes (by flags, and non-coalescent regions) are proposed in {issue}`244`. The
measurements are in {pr}`247` (see {ref}`sec_design_simplification_evaluation`).
Related: {ref}`sec_design_homology_index` (a cache for locating homologous positions, which
composes iedges in the same way), {ref}`sec_design_mutations` (which requires simplification to keep duplication nodes),
{ref}`sec_design_storage` (cached indexes), {issue}`158` (reference lengths).

This note also records **where the discussion has reached** (see
{ref}`sec_design_simplification_discussion`), so that work can resume from it.

## Summary

- **Simplification removes nodes.** {meth}`~giglib.Tables.sample_resolve` only removes the
  parts of iedges that don't lead to samples. Simplification would also remove nodes that carry
  no information about the genealogy of the samples, such as unary nodes, as in _tskit_'s
  `simplify()`.
- **Removing a node means composing iedges.** An iedge maps an interval of a child's genome to
  an interval of its parent's genome, by a shift, optionally reversed. Two such maps in a row
  give another one, so the iedges through a removed node can be replaced by iedges that skip
  it.
- **One operation, several uses.** The same operation, composing iedges, with different rules for
  which nodes to keep, gives both simplification, and the more aggressive homology index
  ({ref}`sec_design_homology_index`), a cache for finding equivalent positions in different
  genomes (e.g. to place recombination breakpoints).
- **Simplification keeps the branch points of the position tree.** Each position of a genome has
  a single parent position, so the ancestry of the samples' positions is a tree. Simplification
  keeps the nodes (in the regions) where lineages of sample positions merge, whether from
  different children (a split) or through two iedges of the same child (a copy), and bypasses
  them elsewhere. So {meth}`~giglib.Tables.find_homology` gives the same results after
  simplifying, which is the main test of correctness.
- **Coalescence and duplication are distinguished.** Both are places where copies of an
  ancestral region split. But only coalescences tell us about demography, and duplications must
  be kept to know which copy of a duplicated region is which.
- **Many choices depend on speed and memory,** and should be settled by measurements on forward
  simulations with structural variants.

## Removing a node: composing iedges

Suppose a child `c` inherits an interval of node `u`, and `u` inherits that interval from its
parent `p`:

```
c ──(iedge A: c's [a, b) -> u's [a', b'))──> u ──(iedge B: u's [a', b') -> p's [a", b"))──> p
```

Each iedge maps positions by a shift, reversed if the iedge is an inversion. Composing the two
gives a single map from `c`'s `[a, b)` to `p`'s `[a", b")`, which is an inversion if exactly one
of A and B is. (With {class}`~giglib.PositionMap`, this is
`PositionMap.from_iedge(A).then(PositionMap.from_iedge(B))`.) So `u` can be removed from this path by replacing A and B with one iedge from
`c` to `p`. In general, the parent interval of A overlaps several iedges above `u`, so A is
split at their boundaries, giving one composed iedge per piece. Chromosomes compose in the same
way: the composed iedge goes from A's child chromosome to B's parent chromosome.

This is exact: the haplotypes of the remaining nodes are unchanged, as long as any mutations
above `u` are moved down (see {ref}`sec_design_simplification_mutations`).

Composing leaves many pieces that abut in both the child and the parent (e.g. where `u` had
several iedges above it, all from the same parent, or where both pieces of a split come from
the same ancestor). These can be merged with {meth}`~giglib.tables.IEdgeTable.squash`, as
_tskit_'s `simplify()` does with edges.

(sec_design_simplification_branch_points)=

## What simplification keeps: the branch points of the position tree

Each position of a genome inherits from a single position of a single parent, so following a
position back in time gives a single lineage. The lineages of all the samples' positions therefore
form a tree, the *position tree* (or a forest, if there are several roots), whose leaves are the
positions of the samples (see {issue}`111`). A **branch point** of this tree is a position of an
ancestral node where two or more lineages of sample positions merge, either

- from **different children** (a split, as at a coalescence in a tree sequence), or
- through **two iedges of the same child**, both inheriting that position (a copy: the parent of a
  tandem duplication, for example).

**Simplification keeps exactly the branch points**, together with the samples. Like _tskit_'s
`simplify()`, it works region by region: a node is kept in the regions where it is a branch point,
and bypassed (by composing iedges) where it is not, unless its non-coalescent regions are kept
(see {ref}`sec_design_simplification_granularity`). A node that is a branch point nowhere is
removed. The ends of lineages that never merge are also kept (as with _tskit_'s
`keep_input_roots=True`): a GIG has no separate record of a genome's length, which is known
only from its iedges and mutations, so without an iedge for each sample position a sample with
missing data at the end of its genome would become shorter.

This definition gives the main test of correctness. The MRCA of any two homologous positions, as
reported by {meth}`~giglib.Tables.find_homology`, is where their lineages merge, so it is a branch
point. So after simplifying, {meth}`~giglib.Tables.find_homology` must give the same results, in
every mode (after relabelling the nodes). And the haplotypes of the samples must be unchanged, once
mutations are moved (see {ref}`sec_design_simplification_mutations`).

**The branch point of a duplication is not the "duplication node" below.** For a tandem
duplication, the copies merge in the *parent* (both copies inherit the same positions of it), so the
parent is the branch point, and is kept. The child, which is the oldest genome containing both
copies (the duplication node, below), is not a branch point: removing it loses only *when* (in
which genome) the duplication happened, not any homology. This agrees with the mutations design,
which asks for "a node with a duplication beneath it" to be kept ({ref}`sec_design_mutations`).
So keeping duplication nodes is an option, for when the timing of duplications matters, e.g. for
nodes that a simulator has flagged as duplications.

## One operation, different rules for which nodes to keep

| | Keeps | Removes |
|---|---|---|
| **Simplification** | samples, and the branch points of the position tree (where lineages split, and where they are copied) | everything else, e.g. unary nodes |
| **Homology index** ({ref}`sec_design_homology_index`) | samples, duplication nodes (in their duplicated regions), and the ends of lineages (and optionally coalescences that save pieces) | unary nodes, ordinary coalescence nodes, *and* the branch points where copies merge |

So the homology index is a more aggressive simplification, kept alongside the real iedges. Both
compose iedges, but in opposite directions: simplification works from the samples up, and the
index from the oldest node down, as whether a node is a duplication node depends on its map to its
kept ancestors, which is only known once they have been dealt with (see
{ref}`sec_design_homology_index_building`). So they share the operation of composing iedges, but
not a single routine.

## Coalescence and duplication

Take a region of an ancestral genome, and follow its copies down to the samples. Any two copies
are either in **different** sample genomes, or in the **same** sample genome, at different
positions (paralogues). Going back in time, the lineages of the two copies eventually merge.

### Defining a duplication node

A tempting rule is to classify each merge by the iedges that the copies pass through: through
two iedges of the *same* child into one parent would be a duplication, and through *different*
children a coalescence. This fails for duplications created by **unequal crossing-over**
(non-allelic homologous recombination, NAHR). There, a child inherits one copy from each parent,
and the copies only merge further back in time, through different children, which looks like a
coalescence. A definition that works in both cases is:

> The **duplication node** of two copies is the oldest node whose genome contains both copies,
> at different positions.

- **Tandem duplication within one parent:** the child contains both copies, and its parent only
  one, so the child is the duplication node.
- **Unequal crossing-over:** the child contains both copies, and each of its parents only one, so
  again the child is the duplication node.

What happens to the two lineages above the duplication node depends on how the duplication
arose:

- **Tandem duplication:** the copies merge immediately, in the parent, as both are copies of one
  interval of the parent's genome. This merge *is* the duplication event: it is not the
  coalescence of two independently inherited lineages, so it carries no information about
  demography.
- **Unequal crossing-over:** the copies come from different parents, and merge further back
  in time, where the two (allelic) lineages coalesce. That merge is an ordinary coalescence.

Whether a split in the genealogy of a region is a "speciation" (orthology) or a "duplication"
(paralogy) depends on whether a duplication node lies between it and the copies: the same
distinction as in gene-tree / species-tree reconciliation.

### Why distinguish them

- **Demography.** Looking backwards in time, only coalescences carry information about
  demography (e.g. population sizes). Duplication nodes mark mutational events in a genome's
  structure.
- **Which copy is which.** Below a duplication node, the copies are at different positions in
  that node's genome, so the node records the identity of each paralogue. Without it, two copies
  in a sample might trace back to the same ancestral region, with no record of which is which
  (see point 2 in the first comment on {issue}`140`).
- **Timing.** Strictly, duplication nodes are not needed to represent the genealogy. If a
  duplication node is unary, removing it just leaves a descendant with two iedges that overlap
  in one ancestor. But that loses when (and in which genome) the duplication happened.

So simplification keeps the branch points where copies merge (see
{ref}`sec_design_simplification_branch_points`). Keeping the duplication nodes themselves, which
record when the duplications happened, is an option for simplification. The homology index needs
them instead, to tell the copies apart, and then needn't keep the branch points where copies merge
(see {ref}`sec_design_homology_index`).

### Finding duplication nodes

For a tandem duplication, the duplication node is easy to find: it is a child with two iedges
whose parent intervals overlap in the same parent. For unequal crossing-over, working from the
samples up, it can only be found by tracking pairs of copies up the graph, to the oldest genome
that contains both: the expensive part. Options:

1. **Only detect the easy case** (overlapping iedges from one parent) in a first version.
2. **Track pairs of copies** during simplification, when ancestral material is passed up the
   graph anyway.
3. **Record duplication nodes when they are created,** e.g. a simulator flags a node as a
   duplication node (a new node flag, such as `NODE_IS_DUPLICATION`, or a column), so they don't
   need detecting at all. Simplification would then keep flagged nodes, and could check or
   update the flags.

Option 3 is cheapest, but only works for GIGs whose creator knows where duplications happened,
and the flags don't survive simplification: bypassing a duplication node passes its role to the
kept node below it, which has no flag, and a node whose copies are no longer both ancestral to the
samples keeps a flag it shouldn't. So duplication nodes are found from the structure of the graph.
Working from the oldest node down instead, as the homology index does (whether built from a set
of tables, or kept up to date as children are born in a forward simulation), finds them all,
including those from unequal crossing-over, without tracking pairs: a node is a duplication node if
its map to its kept ancestors isn't one-to-one (see {ref}`sec_design_homology_index_building`).

## The algorithm

A generalisation of _tskit_'s simplify algorithm (Kelleher et al. 2018), which passes segments of
"ancestral material" up the graph from the samples, using maps rather than shared coordinates:

1. Visit the nodes from the youngest to the oldest. Each node has a list of segments of ancestral
   material, passed up from its children: an interval of the node's genome, the output node that
   it comes from, and the {class}`~giglib.PositionMap` from the node's coordinates to that output
   node's. A sample starts with a segment covering its whole genome, mapping to itself.
2. Find where the node's genome is covered by two or more segments, with a single sweep that
   counts the segments covering each position ({func}`~giglib.intervals.covered_more_than_once`). There,
   the node is a branch point: it is kept (as an output node), with an output iedge from each
   segment's output node to it, covering that segment's intervals there, and passes up one
   segment, mapping to itself. Elsewhere, each segment covers the node's genome alone: the node is
   bypassed there, and the segment is passed up, its map composed with each iedge above. (The
   first implementation cut the genome into pieces covered by the same segments, as
   {meth}`~giglib.Tables.find_homology` does, which made the work grow as the number of pieces
   times the number of segments: see {ref}`sec_design_simplification_scaling`.)
3. Move each mutation above a bypassed region down to the output node of the segment covering
   it, at the mapped position (complementing its derived state if the map is reversed). Remove the
   mutations above regions with no ancestral material.
4. Merge output iedges that abut ({meth}`~giglib.tables.IEdgeTable.squash`), renumber the nodes,
   and return the map from the old node IDs to the new ones.

(sec_design_simplification_granularity)=

## Non-coalescent regions: whole nodes or regions of nodes

A node that is kept is a branch point of the position tree in some regions (where lineages
split, or are copied). Elsewhere it may still be ancestral to the samples, but with lineages
passing straight through it: call these its *non-coalescent regions*. A duplication counts as
a coalescence here: two sample positions whose lineages merge in one position of the node
coalesce there, even if they are in the same genome. So the coalescent vocabulary carries over to
GIGs: a node kept in some regions and not others is *part-coalescent*, and its non-coalescent
regions are where it is not a branch point. (A "pass-through" node usually means one with a
single parent and child in the whole graph, which is a different thing, and "unary" is avoided
for the same reason.) _tskit_'s `simplify()` keeps a node only where it is coalescent, bypassing
it in its non-coalescent regions (Kelleher et al. 2018), and so did giglib's, until the `non_coalescent` option.

Fritze et al. ([2025](https://doi.org/10.1093/genetics/iyaf198)) show that keeping a node in
non-coalescent regions next to where it is coalescent, continuing the same path, gives fewer edges
(an edge on each side of the node can then cover both regions, rather than a third edge bypassing
it), and faster algorithms: their "extend haplotypes" algorithm cut the number of edges by nearly
half, and the time to compute Tajima's D by 10 to 20%, in ARGs simulated with msprime. They
distinguish these *adjacent* non-coalescent regions from *isolated* ones (called "trapped unary
spans" by Wong et al. 2024), which are not next to where the node is coalescent, so don't merge
any edges, but are large: about half the total span of nodes in their simulations of 1,000
samples at 50 Mb. In inferred ARGs, adjacent regions can only be inferred, by parsimony; in a
simulation they are known exactly, as every genome's inheritance is recorded.

For a GIG, it seemed that longer iedges would also mean longer blocks of homology, and so fewer
stabs to walk a chain when placing crossovers (about 70% of the blocks walked end where a
lineage's iedge ends, rather than at a shift in coordinates, see
{ref}`sec_design_finding_homology`). So {meth}`~giglib.Tables.simplify` has a `non_coalescent`
option, applied to the nodes that are kept (nodes that are never a branch point are removed
whatever the option):

- `"remove"` (the default): bypass the node in all its non-coalescent regions, as before;
- `"adjacent"`: keep the node where a lineage passing through it continues from a region where
  the node keeps that lineage (the same lineage, so the same path through the node); this is the
  exact equivalent of extending haplotypes;
- `"keep"`: keep the node in all its non-coalescent regions, isolated ones too.

All three keep the invariants of simplification (haplotypes and homology unchanged, and
simplifying again changes nothing), which are tested for each.

**Measured** (`evaluation/non_coalescent.py`: 50 generations forward from founders with an
msprime-generated history, at 10 Mb, then simplified with each option, one run each). With 20 and
50 diploids, `"adjacent"` kept 4% and 10% fewer iedges than `"remove"` (69,167 against 71,769,
and 93,139 against 103,296), while `"keep"` kept 4% more and about the same (the isolated regions
cost iedges, as Fritze et al. found). Simplifying was faster when keeping more, as fewer pieces are
bypassed: 1.83, 1.63 and 1.55 s with 20 diploids, and 2.88, 2.52 and 2.16 s with 50, for
`"remove"`, `"adjacent"` and `"keep"`. But placing crossovers in the result was about twice as
slow with `"adjacent"` (0.76 against 1.49 ms for chains of 20 kb with 20 diploids, 4.1 against
8.9 ms with 50), and slower still with `"keep"`, with as many stabs or slightly more: each stab
traces lineages through more nodes, and a block of homology is bounded by every iedge on the paths
to the shared node, so merging the iedges on one side of a kept node doesn't lengthen it (the
bypassing iedge it replaces had the same span). So `"remove"` stays the default while placing
crossovers dominates the cost of a simulation. `"adjacent"` gives smaller graphs (e.g. to store or
analyse a result), and may pay for itself once tracing is cheaper per node (a compiled lineage, or
the homology index, which skips non-coalescent regions anyway).

(sec_design_simplification_mutations)=

## Mutations

Mutations are above nodes, not on iedges. If simplification only removes nodes (or regions of
nodes) that are unary, a mutation above a removed region of a node `u` has exactly one descendant
copy, in the nearest descendant `d` that is kept. So it can move to the node `d`, at the
corresponding position. This is found by tracing the *original* iedges from `d` up to `u`: one
iedge if `d` is a child of `u`, or several if a chain of unary nodes is removed. The composed
iedge cannot be used for this, as it maps `d`'s coordinates to those of the node above `u`, not
of `u` itself. The mutation's derived state is complemented if that path includes an odd number
of inversions. Its time stays valid: it was between the times of `u` and of `u`'s parent, `d` is
younger than `u`, and after composing iedges, `d`'s parent in that region is `u`'s parent (or an
older kept ancestor). A region with several copies is a coalescence or a duplication, so its node
is kept, and its mutations stay above it.

## Related questions (out of scope here)

- **Multiple counting.** Duplicated regions can share the same coalescence nodes above their
  duplication node, so naively counting coalescences across the genome (e.g. to infer
  demography) would count those coalescences more than once. This is a question for the theory
  and the statistics computed from a GIG, rather than for the design of the data structure, and
  probably needs a place of its own.

(sec_design_simplification_evaluation)=

## Evaluation

Many of the choices above depend on speed and memory, so should be decided by measurement, using
the `evaluation/` folder at the root of the repository (modelled on
[tsdate's](https://github.com/tskit-dev/tsdate/tree/main/evaluation)): scripts that are run by
hand, are not part of the package or the unit tests, record their results with the giglib
version and commit, and have their own requirements. Simplification would add cases to
`evaluation/performance.py` (see `evaluation/README.md`).

### A forward simulator

The evaluation needs forward simulations with recombination and structural variants: tandem
duplications, deletions, inversions, and unequal crossing-over (to create duplications that are
hard to detect). The Wright-Fisher simulators in `giglib.tools.simulation` are a starting
point, but only include inversions. A simulator could live in `evaluation/` (if only used there), or in
{ref}`giglib.tools <sec_tools>` (if also useful to users). It would record the true duplication
nodes, so that detection methods can be checked against them.

### What to measure


- **Time and peak memory** of simplifying, against population size, number of generations,
  genome length, and the rates of recombination and of each kind of structural variant.
- **Size of the output** (numbers of nodes and iedges), for each way of treating non-coalescent
  regions (see {ref}`sec_design_simplification_granularity`).
- **Cost of finding duplication nodes:** detecting the easy case only, tracking pairs of copies,
  and using flags set by the simulator.
- **How often to simplify** in a forward simulation (every generation, or every *k*
  generations), as in _tskit_'s forward simulation tutorial.

(sec_design_simplification_scaling)=

### Scaling with population size

The first implementation cut a node's genome into pieces covered by the same segments, and added
an output iedge for each segment in each piece where two or more met, merging the pieces of an
iedge afterwards ({meth}`~giglib.tables.IEdgeTable.squash`). Where many lineages meet, e.g. at the
common ancestor of the founders of a forward simulation, each with its own crossovers, there are
many pieces, and each lineage was cut at all of them: in a simulation of 3,000 genomes, two
simplifications added about 2 million iedges, to give 47,000. The results were right, but the
work grew as the number of pieces times the number of lineages, so the cost of simplifying per
meiosis grew with the population size, where _tskit_'s doesn't.

Finding where two or more segments meet by counting them, in one sweep, and then adding each
segment's iedges there already merged, gives exactly the same results (checked on random tables,
and on simulations with microsatellites, inversions, and genomes from a single base), with work
that grows with the number of intervals. In the evaluation case `scaling_population` (a
Wright-Fisher simulation without structural variants, simplified every 10 generations),
simplifying took 26, 35, 74 and 158 µs per meiosis for populations of 100, 300, 1,000 and 3,000
genomes, and now takes 19 to 21 µs, whatever the size. It still grows slowly with the depth of
the graph (19 to 38 µs as it deepens from 20 to 540 generations, for 100 genomes), and is about
ten times slower than _tskit_'s (about 2 µs), as it is in Python.

(sec_design_simplification_horizon)=

### Restricted simplification: up to a time horizon

Each call of {meth}`~giglib.Tables.simplify` re-traces the whole retained graph, from the samples
to the roots, as _tskit_'s does. In a forward simulation from founders with an msprime-generated
history, almost all of that work is re-tracing the history, which comes out unchanged: 10 to 24 s
per simplification at 50 Mb (case `population_size`), against about 1 ms per meiosis. (Before
{pr}`320`, most of it was row-by-row work in Python; sorting, the main cost in _tskit_, was only
0.5 s.)

**Why keep the history?** _tskit_-based simulations avoid this cost by simulating forward without
one, and adding it afterwards, by *recapitation* (e.g. SLiM, then msprime). A GIG can't wait: the
founders' history is what makes them homologous to each other, so it is needed to place
crossovers while the simulation runs. This is part of the general question of how to avoid
"simulating from the origin of life" ({issue}`126`). The history has two jobs:

1. **Haplotypes:** the founders' sequences come from the mutations above them. These could be
   pushed down onto the founders (the *pseudo-roots* of {issue}`126`).
2. **Homology:** which positions of the founders correspond, and how closely. For founders
   converted from msprime, this is all in the coordinates of the alignment, so the history could
   be replaced by a flat genealogy: a single root at +inf whose genome is the alignment, each
   founder inheriting the runs of it where it has no gap, with its own states as mutations.

But a flat genealogy doesn't scale: each founder needs its own iedges wherever its coordinates
differ from the root's (at each indel or microsatellite where it differs; a SNP only needs a
mutation), about every 2 kb at 50 Mb with microsatellites, so about 25,000 per founder, or 500
million for 20,000 founders, against about a million for the msprime-generated history of a few
hundred genomes (and each founder needs its own mutations for all its variants, SNPs included). The trees are the compressed form of the founders' variation (shared ancestry records each
variant once), and they also keep the founders' genealogy, and which homologues are closer. So the
history should be kept, but not re-traced.

**Restricted simplification** ({pr}`325`, the `horizon` argument of {meth}`~giglib.Tables.simplify`):
lineages are traced from the samples back to the horizon, and no further. Nodes at or above the
horizon (as old as it, or older) are kept unchanged, with all their iedges and mutations
(renumbered, but copied as whole columns, as fast as copying arrays), so the iedges above them
still fit. Below the horizon, the output is as from a full simplification that kept the nodes at
or above the horizon as samples (which is tested). Without a horizon, simplification is as before.

**What it gives up:** the output is minimal only below the horizon: above it, nodes that are no
longer coalescent, or no longer ancestral to the samples, are kept. So restricted simplification
is a choice of the caller, and needs a full simplification from time to time, and at the end. It
was earlier considered and not adopted, as the cost seemed mostly Python, which a compiled
`simplify` ({issue}`138`) would cut; but re-tracing an unchanged history is wasted work in any
language, and here it can't be avoided by recapitation.

**Where to set the horizon:** at the founders' time, for a simulation from founders with an
msprime-generated history, so that the cost of each simplification depends on the forward
simulation, as it would with recapitation. (If the founders are at time 0, and the forward
generations at negative times, the horizon is 0 throughout.) A horizon that moves (e.g. to the
time of the last simplification, as in fwdpy11's edge buffering) would save more, but would also
keep forward-time nodes that are no longer needed until the next full simplification, so isn't
proposed for now.

**Measured** ({pr}`325`, case `population_size`, 50 Mb, medians of 3 runs): restricted
simplification at the founders takes 1.1, 1.4 and 2.0 s for 10, 30 and 100 diploids, against 13.5,
18.3 and 26.2 s for a full simplification before (12 to 13 times faster). Most of the rest is work
over whole tables (rebuilding indexes, and building the `Graph`), which is cheap per row. Keeping
the history whole keeps 26% more iedges with 10 diploids (727,000 against 577,000), but only 1%
with 100. Merging adjacent iedges ({meth}`~giglib.tables.IEdgeTable.squash`) with whole columns,
rather than row by row, also made a full simplification about 16% faster. How often to simplify,
in each way, as a simulation goes, is discussed, with measurements, in
{ref}`sec_tools_simulation_realistic_start`.

### Checks of correctness

These belong in the unit tests (or slower validation scripts), not in the performance scripts:

- {meth}`~giglib.Tables.find_homology` gives the same results after simplifying, in every mode
  (after relabelling the nodes), on graphs with structural variants (e.g. from the simulators of
  tandem duplications, microsatellites, and genomes from a single base pair).
- Haplotypes of the remaining samples are unchanged by simplification, including missing data,
  except that a sample whose genome was only known to be longer from descendants that are removed
  becomes shorter (losing only missing data: a GIG has no record of genome lengths, see
  {issue}`158`).
- Simplifying twice gives the same as simplifying once.
- With no structural variants, the result matches _tskit_'s `simplify(keep_input_roots=True)`
  (after converting with `to_tree_sequence()`).
- If duplication nodes are kept, those detected match those recorded by the simulator.

(sec_design_simplification_discussion)=

## Discussion so far

Recorded so that the work can be picked up again later. The discussion happened in a
conversation about the giglib API, mutations, and storage (November 2026), and in {issue}`140`.

**Agreed, or leaned towards:**

- Simplification and the homology index ({ref}`sec_design_homology_index`) are bound together,
  as both compose iedges, with different rules for which nodes to keep.
- Coalescence and duplication nodes should be distinguished. The two main reasons are knowing
  which copy of a duplicated region is which, and that only coalescences inform demography
  (raised by Yan Wong).
- The definition of a duplication node above ("the oldest node whose genome contains both
  copies, at different positions") was proposed so that duplications created by unequal
  crossing-over are handled. It has not been challenged, but has not been formally agreed.
- Simplification keeps the branch points of the position tree, region by region, so that
  {meth}`~giglib.Tables.find_homology` gives the same results afterwards (proposed in November
  2026, after the homology work of {issue}`111`; see
  {ref}`sec_design_simplification_branch_points`). For a duplication, the branch point is the
  node with the duplication beneath it, as the mutations design says. Keeping the duplication
  nodes themselves (which record when duplications happened) is an option.
- Many choices should be **decided by efficiency**, measured with a forward simulator (see
  {ref}`sec_design_simplification_evaluation`), rather than settled in advance.
- The multiple-counting question (duplicated regions sharing coalescences) is theory rather than
  design, and needs a place of its own.

**Done since:** simplification, with the checks of correctness ({pr}`241`, which also keeps the
ends of lineages, so that samples don't lose missing data at the ends of their genomes), and
evaluation cases showing that it makes finding homology 2.5 to 40 times faster ({pr}`247`).
Simplifying no longer grows with the population size, per meiosis ({pr}`273`, see
{ref}`sec_design_simplification_scaling`). **Next:** the options in {issue}`244`. (The homology
index, which measurements in {pr}`272` showed would be needed if homology were found by tracing
whole genomes, is deferred, now that crossovers are placed by stabbing single positions: see
{ref}`sec_design_homology_index`.)

## Open questions

- Should keeping duplication nodes be an option? They are found from the graph, not from flags
  (see "Finding duplication nodes" above). {issue}`244` also proposes keeping nodes with given
  flags, for other uses.
- Should simplification optionally keep non-coalescent regions of part-coalescent nodes, or
  other nodes (e.g. those with mutations), as _tskit_'s `simplify()` can ({issue}`244`)?
- Should `sample_resolve()` become an option of `simplify()`?
