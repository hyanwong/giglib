(sec_design_annotations)=

# Inherited annotations

**Status: Proposed.** How a simulator can attach facts to the positions of genomes (e.g. that a
position is in a centromere, or its rate of recombination or mutation), and keep them attached as
genomes are rearranged, without a reference. Recombination maps are one use of this (see
{ref}`sec_design_recombination_maps`). Related: {issue}`186` (suppressing crossovers in
centromeres).

## Summary

- **Annotations are defined on some genomes, and inherited by the others.** The genomes on which
  they are defined are the *anchors*: the founders in a forward simulation, or the samples in a
  backward one. Every other genome's annotation follows from the anchors and the graph.
- **So nothing new needs to be stored in the graph.** The anchors' annotations can be node
  metadata, and any other genome's annotation can be found by tracing through the iedges to the
  anchors.
- **A simulator can pass annotations on as it goes,** rather than tracing: down to each child as it
  is born (forward), or up to each ancestor as it is created (backward). This is faster, but
  must give the same answer as tracing.
- **_giglib_ provides helpers, not a model:** a type for an annotation along a genome, a
  function to carry one through an iedge (in either direction), and a function to find a genome's
  annotation by tracing. Which annotations to use, and what they mean, are up to the simulator.

## Annotations without a reference

Without a reference, a position has no fixed coordinate to attach a fact to: its coordinates
change with every insertion, deletion and rearrangement in its lineage. What a position does have
is its ancestry, so the answer is to attach facts to positions of some genomes, and let other
genomes inherit them through the iedges, as they inherit alleles.

- **Copied material** inherits the annotation of its source, e.g. a new copy of a centromeric
  repeat unit is centromeric, so a centromere stays a centromere however much its repeats expand
  or contract.
- **New material** (inserted positions with no parent, see {ref}`sec_design_insertions`) has no
  ancestor to inherit from, so gets a default, or a value chosen by the simulator when it creates
  the insertion.
- **This is a modelling assumption,** suited to features that follow the sequence over the
  timescale simulated. Features that depend on the current sequence (e.g. recombination hotspots
  set by PRDM9 binding motifs, which change as the motifs mutate), or on context (e.g. sex), are
  better found from alleles, which {class}`~giglib.Graph` can decode from mutations, or set by the
  simulator directly.

## Microsatellites: annotated at their node of origin

A microsatellite is a natural case. Its repeat units are copies of one another, so it can be
annotated where the copying started: an interval of its *node of origin* (the interval of its first
unit), and found in any genome as the positions that descend from that interval:

- **A microsatellite with no recorded history**, e.g. one converted from msprime with
  {func}`giglib.tools.indels.from_tree_sequence`, has a *microsatellite repeat ancestor*: a node at
  time +inf whose genome is a single repeat unit, of which all its units are copies. Its metadata
  says which microsatellite it is (its position in the original tree sequence, and its motif).
- **A microsatellite that arises in a simulation** (*de novo*, e.g. by the expansion of a short
  motif) has as its node of origin the genome in which it arose, and the annotated interval is that
  of the motif there, which a simulator could record in the same way. The forward microsatellite
  simulator doesn't model these yet.

Either way, a genome's microsatellites are the positions that descend from the annotated interval
of a node of origin: not all the positions homologous to it (the rest of a de novo origin's genome
has homologues too, and so may the motif in genomes older than the microsatellite), but those whose
lineages pass through that interval. So they could be found from the graph alone, by tracing,
rather than having to be recorded alongside it (as
the simulators do now, e.g. to continue a simulation from a GIG with
{meth}`~giglib.tools.simulation.microsatellites_forward.DTWF_microsatellite_sim.run_from_graph`).
The annotation is on a node of origin, rather than on the anchors: unlike the anchors, it doesn't
depend on which genomes the simulation started from.

## Annotations of positions, and of breaks

Some annotations are of *positions* (e.g. whether a position is in a centromere, or its mutation
rate). Others are of *breaks* between adjacent positions: a crossover happens between two
positions, so a recombination rate is a property of the break `b`, between positions `b - 1` and
`b`.

The difference matters at the joins between iedges. A break within an iedge is inherited: its two
positions are adjacent in the parent too (in the opposite order, through an inversion). But a break
at the join of two iedges is a new adjacency, made by the rearrangement, which no ancestor has. So
it has no ancestral value, and gets a default, as new material does. Going up (from child to
parent), such a break is simply not carried, as its positions aren't adjacent in the parent.

## Finding a genome's annotation

There are two ways, which must give the same answer:

- **By tracing** through the iedges, from the genome to the anchors: up to the founders, or down to
  the samples. This works for any genome in the graph, at any time, but costs about as much as
  finding homology, or more (tracing to a root goes further back than to an MRCA).
- **By passing annotations on during a simulation:** a simulator knows a genome's iedges when it
  adds them, so can carry the annotations across them, at about the cost of adding the iedges. A
  forward simulator carries them down, from the parents to each child as it is born. A backward
  simulator carries them up, from the children to each ancestor as it is created. The annotations
  of the current genomes are then simulator state, like the loci of the
  {ref}`microsatellite simulator <sec_tools_simulation_microsatellites_forward>`, and a cache of what
  tracing would give.

**Going up needs a rule for disagreements.** Going down, a position inherits from exactly one
position of one parent, so its annotation is well defined. Going up, a position of an ancestor can
be inherited by several children, whose annotations may differ, unless the anchors' annotations
are consistent with their shared ancestry. The simplest rule is to require consistency, and raise an
error if children disagree, as this probably means the anchors' annotations were set up wrongly.

## Storing annotations

Only the anchors' annotations are input, so no new table is needed:

- **As node metadata** of the anchors. Node metadata moves with the nodes when they are renumbered
  or removed (e.g. by {meth}`~giglib.Tables.sort` or {meth}`~giglib.Tables.simplify`), so needs no
  extra bookkeeping. Simplification keeps the ends of lineages, so a founder is only removed if
  none of its material is inherited, when its annotation is no longer needed.
- **Held by the simulator,** keyed by node ID. This must be kept in step with the tables: after
  {meth}`~giglib.Tables.simplify`, rekey them with the node map it returns, dropping those of removed
  nodes (which the node map gives as -1), as the
  {ref}`single-origin simulator <sec_tools_simulation_single_origin>` does for its population. A
  kept node's positions don't change, so its annotation stays valid.

**A table, if ever needed.** If annotations that change along lineages need storing in the graph
(e.g. a hotspot that arises in one lineage), the general form is a table like the mutation table,
but for intervals: a row `(node, chromosome, left, right, value)` means that, from that node down,
these positions have this value, unless a more recent row changes it. The anchors' annotations
would then be rows at the anchors, and finding a genome's annotation the same as decoding its
alleles. {meth}`~giglib.Tables.simplify` would move rows down to kept nodes, mapping their
positions, as it does mutations. This is worth adding only once a simulator needs it.

## Helpers

These would be in `giglib.tools`, for simulators to use or not:

1. **An annotation along a genome:** piecewise-constant values over intervals (of positions, or of
   breaks), with the value at a point, and, for numerical values such as rates, the total and
   cumulative sums, and the inverse of the cumulative sum (to choose a break in proportion to a
   rate).
2. **Carrying an annotation through an iedge,** from parent to child or from child to parent,
   through its {class}`~giglib.PositionMap` (reversed through an inversion), with a default for
   what isn't inherited (new material, and breaks at joins).
3. **Finding a genome's annotation by tracing,** given the anchors' annotations. This is for
   genomes that aren't current, and for tests: annotations passed on during a simulation must
   equal those found by tracing.

## Steps

Each step is a separate pull request, useful on its own:

1. **Annotations of positions, carried down:** helper 1 for positions, and helper 2 from parent to
   child. Tests through duplications, deletions, inversions and new material.
2. **Tracing:** helper 3, and a test that annotations passed on during the single-origin simulation
   are those found by tracing, before and after simplification.
3. **Annotations of breaks:** helpers 1 and 2 for breaks, with the default at joins.
4. **Recombination maps:** using them to place crossovers (see {ref}`sec_design_recombination_maps`),
   e.g. a centromere that stays cold in the single-origin simulation as it expands.
5. **Carrying up,** for backward simulators, with the rule for disagreements.

## Open questions

- **Several annotations at once** (e.g. a centromere label and a recombination rate): one annotation
  of tuples, or separate annotations, each carried separately?
- **Values that aren't piecewise constant,** e.g. positions of loci whose lengths change by
  mutation, as in the microsatellite simulator: are these annotations, or simulator state of
  their own?
