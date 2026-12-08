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
  backward one. Every other genome's annotation follows from the anchors and the graph, except
  for values set when an event is made (e.g. by an insertion policy, below), which are derived by a
  rule on the iedges, or recorded where they are set.
- **So, for inherited annotations, nothing new needs to be stored in the graph.** The anchors'
  annotations can be node metadata, and any other genome's inherited annotation can be found by
  tracing through the iedges to the anchors.
- **A simulator can pass annotations on as it goes,** rather than tracing: down to each child as it
  is born (forward), or up to each ancestor as it is created (backward). This is faster, and
  must give the same answer as tracing, for values that are inherited, derived or recorded.
- **An annotation covers regions, not points:** every position has a value (stored as the
  intervals between changes of value, adjacent intervals with the same value merged), so a region
  that grows, shrinks or loses its start keeps its value wherever its positions are inherited.
- **Each kind of annotation declares its type of value, its default for new material, and an
  insertion policy:** whether material inserted from elsewhere (e.g. a transposable element)
  keeps its own value, takes that of where it lands, or a combination. Policies other than
  keeping its own value are applied when the insertion is made.
- **Proposed: annotations can always be reconstructed from the founders and the history,** with
  values set at events derived by rules on the iedges, or recorded in the metadata of the node
  where they were set (kept by simplification), and a GIG output by a simulator enough to resume
  it, with the current genomes' annotations in their node metadata. No new table is needed.
- **Annotations cost about as much as the simulator's own record of its loci** (`Loci`): a copy of
  each child's intervals at its birth, and memory for the current genomes only.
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

## Annotations are of regions

An annotation gives a value to every position of a genome: it is a function along the genome,
stored as the intervals over which it is constant (and their values), with adjacent intervals of
the same value (and direction, below) merged. It isn't a set of points (e.g. where a centromere
starts), as only regions are inherited correctly through rearrangements:

- **A region grows and shrinks with its material.** A microsatellite whose founder has a 2 bp unit
  at positions `[100, 102)` is annotated there; when it expands, by copying its last unit, the
  copies inherit the annotation, so the annotated region grows with the array, with no special
  logic. The same holds for a centromere's array.
- **A deletion keeps the rest of a region.** If the start of a centromere is deleted, the remaining
  centromeric positions are still annotated as centromeric (e.g. with a low rate of
  recombination). Had only the start of the centromere been recorded, the deletion would have lost
  it.
- **Tandem duplications copy a region,** so each copy of a copy-number variant carries the region's
  value.

## Kinds of annotation, and their values

Each kind of annotation has a type of value:

- **Discrete** (0 or 1), e.g. whether a position is in a microsatellite, a centromere or an exon.
- **Categorical** (an index), e.g. the gene a position is in (-1 for non-genic, then gene 0, gene
  1, ...), a transposable element's family and copy (below), or the founder a position descends
  from (as {func}`~giglib.tools.features.painted` finds by tracing).
- **Numeric**, e.g. a rate of recombination or mutation.

and declares a default for new material (positions with no parent), and an insertion policy
(below). Several kinds can be used at once, each carried separately.

**A kind can be oriented:** each of its intervals then also has a direction, relative to the
anchor on which it was defined, which is reversed when it is carried through a reversed iedge (an
inversion), written, as for the features drawn by {func}`giglib.tools.viz.plot_genome`, as an
interval whose end is before its start. E.g. a transposable element's annotation is oriented, so
the relative orientation of two copies can be read from it, and so is the region found by
{func}`~giglib.tools.features.homologous_intervals`. Adjacent intervals then merge only if their
values and directions are the same.

## Insertions: inherit, adopt or combine

Deletions and tandem duplications have obvious effects on an annotation (above), but material
inserted from elsewhere in the genome (a transposable element, or any translocation) raises a
question: does the inserted material keep its own value, or take that of where it lands? This is
a property of the kind of annotation, not of the event:

- **Inherit:** the inserted material keeps the value of its source (the default, as for any copy).
  E.g. a transposable element that inserts into a microsatellite isn't itself a microsatellite.
- **Adopt:** the inserted material takes the value at the insertion point. E.g. a transposable
  element that inserts into a centromere becomes part of the centromere, at least for suppressing
  crossovers.
- **Combine:** e.g. the larger, the smaller, or the mean of the two values (for numeric kinds).

So a single insertion can be handled differently by different kinds: a transposable element
inserted into a centromere keeps its family (inherited, though it gets a new copy ID, below), and
also becomes centromeric (adopt). An insertion exactly at a boundary between two values needs a rule for
adopting (e.g. the value to its left, or the default).

**Policies other than inherit are applied when the insertion is made.** A simulator applies the
policy when it makes the insertion (passing the annotations on as it goes), and the result is then
inherited as usual. Tracing a TE back through the iedges leads to its source, not to where it
landed, so the adopted value isn't simply inherited. But the graph does record where it landed: at
the node where the insertion was made, the TE's iedge lies between iedges from positions that are
adjacent in the parent. So whether tracing can find the adopted value depends on how the policy is
defined, and on what simplification leaves (see {ref}`below <sec_design_annotations_reconstructing>`).
The same holds for any other value assigned when an event is made, such as a new TE's copy ID
(below).

## Transposable elements

Transposable elements (TEs) often insert into other TEs, and a TE that excises (cut-and-paste) can
leave fragments of itself behind. Both are handled if a TE's annotation is categorical, with a
value for each copy (its family and an ID for the copy), rather than just its family:

- **A new copy gets a new copy ID.** Its family is inherited from its source, but its copy ID is
  assigned by the simulator when it makes the insertion, so (like an adopted value) is a change
  made at the event, not inherited: recorded as the simulation runs, unless the ID is derived
  from the node and position of the insertion, so can be reconstructed (see
  {ref}`below <sec_design_annotations_reconstructing>`). From
  then on, the new copy's ID is inherited by its descendants as usual. Copy IDs are assigned
  only when a TE inserts itself: a TE copied as part of a larger duplication (e.g. a segmental
  duplication) keeps its ID, so its copies are separate runs with the same ID, unless they are
  exactly adjacent (a tandem duplication of just the TE), when they merge into one run, as for a
  tandem repeat. Duplications usually include flanking sequence, so the copies are usually
  separate.
- **A TE inserted into another** splits its host into two pieces with the same copy ID, so they are
  recognised as one disrupted element, and the inserted TE has its own copy ID.
- **An excision** deletes most of the element; the positions left behind keep the copy ID, so are
  recognised as a fragment of it. Recombination between a retrotransposon's long terminal repeats,
  leaving a solo LTR, is the same case.
- **Non-allelic homologous recombination (NAHR) between copies** (see
  {ref}`sec_design_recombination`) can use the annotation to find nearby copies of the same family,
  and their relative orientation, as the annotation is oriented (above). This needs no common
  source for the copies (e.g. copies annotated on a founder, with no ancestry recorded), as the
  direction of each is set where it is defined.

## Microsatellites and centromeres as annotations

The microsatellites and centromere of the
{ref}`forward microsatellite simulator <sec_tools_simulation_microsatellites_forward>` are kept
as simulator state (`Loci`: each genome's loci, as an offset and a number of units, with the same
loci in every genome). As regions, they could be annotations instead: categorical, with a value for
each microsatellite (an ID, with its unit length kept alongside), whose region is the array. This
can represent copies, which `Loci` can't: a microsatellite in a region duplicated elsewhere becomes
two separate runs with the same ID, and so does one interrupted by an insertion, as real
interrupted repeats are. Copies that are adjacent can't be told apart, though: a tandem duplication
of a whole array and expansions by the same number of units both give one longer run (as adjacent
intervals of the same value merge), so copy number is the number of separate runs, not of
duplications. For a tandem repeat, this is arguably right, as a duplicated array is just a longer
one. It also answers the question (below) of whether loci whose lengths
change are annotations: as regions, they are. The simulator would still need to find a
microsatellite's last unit (to copy or delete it), which is the end of its region.

## Annotations as the basis of rules, and of drawing

Annotations give one mechanism for the rules that are now special cases in the simulators:
crossovers are excluded where the microsatellite or centromere annotation is set, transposable
elements insert only where the gene annotation is -1 (non-genic), and so on. And an annotation
evaluated on a genome is a set of intervals for each value, which is the form of the *features*
drawn by {func}`giglib.tools.viz.plot_genome` (see {ref}`sec_design_visualisation`), so drawing
annotations needs nothing new.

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

There are two ways, which must give the same answer, except for values held only by the simulator
({ref}`below <sec_design_annotations_reconstructing>`):

- **By tracing** through the iedges, from the genome to the anchors: up to the founders, or down to
  the samples. This works for any genome in the graph, at any time, but costs about as much as
  finding homology, or more (tracing to a root goes further back than to an MRCA).
- **By passing annotations on during a simulation:** a simulator knows a genome's iedges when it
  adds them, so can carry the annotations across them, at about the cost of adding the iedges. A
  forward simulator carries them down, from the parents to each child as it is born. A backward
  simulator carries them up, from the children to each ancestor as it is created. The annotations
  of the current genomes are then simulator state, like the loci of the
  {ref}`microsatellite simulator <sec_tools_simulation_microsatellites_forward>`: for inherited
  annotations, a cache of what tracing would give, and for values set at events, the only record
  of them, unless they are derived or recorded ({ref}`below <sec_design_annotations_reconstructing>`).

**Going up needs a rule for disagreements.** Going down, a position inherits from exactly one
position of one parent, so its annotation is well defined. Going up, a position of an ancestor can
be inherited by several children, whose annotations may differ, unless the anchors' annotations
are consistent with their shared ancestry. The simplest rule is to require consistency, and raise an
error if children disagree, as this probably means the anchors' annotations were set up wrongly.

(sec_design_annotations_reconstructing)=

## Reconstructing annotations from the founders and the history

**Proposed.** Every genome's annotation should be found from the anchors' annotations and the
history recorded in the GIG, so that a GIG is a complete record, as it is of alleles (given the
mutations), and so that annotations passed on during a simulation can be tested against tracing.
Inherited values are, already. A value set when an event is made (e.g. an adopted value, or a new
TE's copy ID) can be handled in one of three ways:

1. **Derived:** set by a rule that depends only on the iedges, which record where material came
   from, but not what kind of event moved it. E.g. "material from elsewhere, between iedges from
   positions adjacent in the parent, adopts the value at that junction in the parent" can be applied
   when tracing as well as when the insertion is made, and so can a copy ID derived from the node and
   position of the insertion. The rule must be the same in both places, and can't depend on the kind
   of event (a TE insertion, a translocation and the extra copy of a tandem duplication can look
   alike), or on random choices. Nothing needs storing.
2. **Recorded in node metadata:** the metadata of the node where the value was set says that these
   positions have this value, for this kind, and tracing reads it as it reads the anchors'. Node
   metadata moves with its node when nodes are renumbered, and the simulator passes these nodes to
   {meth}`~giglib.Tables.simplify` (with `keep`), so that they aren't removed. This allows any value
   (a random choice, the kind of event, a value from outside the graph, such as a hotspot that
   arises in one lineage), at the cost of a kept node for each such event; TE insertions, for
   example, are rare compared with births.
3. **Held only by the simulator:** allowed, and no slower, but the values can't be checked by
   tracing, and are lost for genomes that are no longer current.

The first two make annotations reconstructable, and are recommended; the third is allowed where a
simulator doesn't need that.

**Simplification can hide where an insertion landed,** which matters for derived values. If the
node where a TE was inserted is simplified away, its descendants' iedges are composed through it,
and usually still show the TE between iedges from adjacent positions of the parent. But a later
event before the next kept node can change that: e.g. a deletion of the TE's flanks, another
insertion at the same junction, or a crossover at the TE's edge. So a rule applied at insertions
also needs simplification to keep the nodes where they were made, as for recorded values.

**A GIG output by a simulator must be enough to resume it.** The simulator writes the current
genomes' annotations into their node metadata when it outputs a GIG (the current genomes are
samples, so simplification keeps them). For derived and recorded values this is a cache of what
tracing would give (tests compare the two), which could be left out to keep the output small, at
the cost of tracing on resuming; for values held only by the simulator, it is the only record.
Resuming then needs nothing but the GIG (e.g. {meth}`~giglib.tools.simulation.microsatellites_forward.DTWF_microsatellite_sim.run_from_graph`
wouldn't need its `loci` argument).

**No new table.** A table of annotations that change along lineages (like the mutation table, but
for intervals) could hold the same records as node metadata, but adding a table to the core would
need very strong justification.

(sec_design_annotations_storing)=

## Storing annotations

The anchors' annotations are input, and so are values recorded at events (see
{ref}`above <sec_design_annotations_reconstructing>`). They can be kept:

- **As node metadata** of the anchors, and of the nodes where values were recorded. Node metadata
  moves with the nodes when they are renumbered or removed (e.g. by {meth}`~giglib.Tables.sort` or
  {meth}`~giglib.Tables.simplify`), so needs no extra bookkeeping. Simplification keeps the ends of
  lineages, so a founder is only removed if none of its material is inherited, when its annotation
  is no longer needed; nodes where values were recorded are kept by passing them to `simplify`.
- **Held by the simulator,** keyed by node ID. This must be kept in step with the tables: after
  {meth}`~giglib.Tables.simplify`, rekey them with the node map it returns, dropping those of removed
  nodes (which the node map gives as -1), as the
  {ref}`single-origin simulator <sec_tools_simulation_single_origin>` does for its population. A
  kept node's positions don't change, so its annotation stays valid.

**Only the current genomes need annotations,** besides the anchors. In a forward simulation,
annotations are passed on to children, so a genome's annotation can be dropped as soon as it can no
longer be a parent (e.g. once the next generation is born), whether or not simplification keeps
its node: ancestors kept as branch points don't need one, as tracing starts from the anchors. So a
simulator holds annotations for at most two generations, the parents and the children being born,
plus the anchors (kept while they are in the graph, for tracing and tests). For values held only
by the simulator, dropping a genome's annotation loses them for that genome (its descendants still
have them, passed on at birth).

## Cost

Passing annotations on doesn't need {meth}`~giglib.Tables.find_homology`, or any tracing: a child's
annotation is made from its parents' through the iedges the simulator has just made for it. For
each iedge, the parent's intervals within it are found by bisection, taken as a slice, shifted into
the child's coordinates (and reversed through an inversion), and the slices joined, with adjacent
intervals of the same value merged. That is a few numpy operations per iedge, plus a copy of the
child's intervals, much as the microsatellite simulator's `Loci` already does at every birth (by
joining slices of the parents' arrays at the crossover). With, say, 25,000 microsatellites on a
50 Mb chromosome, that copy takes tens of µs, against about 1 ms to place a crossover. So the cost
is small, provided that:

- **Carrying is vectorised:** a slice per iedge, never a Python loop over intervals.
- **Rules look up annotations directly,** e.g. whether a proposed break is in an excluded region,
  by bisection of the annotation, rather than building a list of excluded intervals for every
  crossover (or the list is built once per genome, and reused for all its meioses).
- **Tracing (helper 3) stays out of the simulation loop.** It costs about as much as finding
  homology, but is only for genomes that aren't current, and for tests.

**Memory is the larger concern.** Each current genome holds its own annotation: at 10,000 diploids,
two generations are 40,000 genomes. `Loci` is compact, as every genome has the same loci in the
same order: an `int32` offset from a shared reference and an `int32` number of units, 8 bytes per
microsatellite (about 8 GB at that scale). A general annotation can't share a reference, as copies
and deletions make genomes differ, and as `int64` starts, ends and values, with the default
intervals between microsatellites, it would take about 6 times as much. Storing only where the
value changes (an annotation covers every position, so each interval ends where the next starts),
with `int32` positions (enough for chromosomes up to 2 Gb), brings this to about twice `Loci`.
Sparse kinds, such as a centromere or a recombination map, cost little.

So step 1 should benchmark carrying a 25,000-interval annotation through a typical child's iedges
(aiming for well under 0.1 ms per birth), and step 4, replacing `Loci`, should not slow the
microsatellite simulator or use much more memory, measured with `evaluation/performance.py`.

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
   genomes that aren't current, and for tests: inherited annotations passed on during a simulation
   must equal those found by tracing.

## Steps

Each step is a separate pull request, useful on its own:

1. **Annotations of regions, carried down:** helper 1, for regions of each type of value, and
   helper 2 from parent to child, with the default for new material. Tests through duplications,
   deletions, inversions and new material.
2. **Tracing:** helper 3, and a test that inherited annotations passed on during the single-origin
   simulation are those found by tracing, before and after simplification. {func}`~giglib.tools.features.painted`
   and {func}`~giglib.tools.features.homologous_intervals` are then annotations found by tracing
   (a founder ID set on each founder, and an oriented region set on an ancestor, so that its
   reversed intervals are reversed, as now), so can be written with it, giving the same results.
3. **Insertion policies:** inherit, adopt and combine, applied when a simulator makes an insertion,
   with the rule at boundaries.
4. **Microsatellites and centromeres as annotations,** in place of `Loci`, giving copy number,
   and resuming from the annotations in the node metadata of an output GIG, rather than a separate
   `loci`.
5. **Annotations of breaks:** helpers 1 and 2 for breaks, with the default at joins.
6. **Recombination maps:** using them to place crossovers (see {ref}`sec_design_recombination_maps`),
   e.g. a centromere that stays cold in the single-origin simulation as it expands.
7. **Transposable elements:** insertions (only where allowed by other annotations, e.g.
   non-genic), with a copy ID for each, nesting, and excision leaving fragments.
8. **Carrying up,** for backward simulators, with the rule for disagreements.

## Decided

- **Several annotations at once** (e.g. a centromere label and a recombination rate) are separate
  kinds, each carried separately, as each has its own type and insertion policy.
- **Loci whose lengths change by mutation** (e.g. microsatellites) are annotations, as regions:
  the region grows and shrinks with the array.

## Open questions

- **The rule for adopting at a boundary,** when an insertion falls between two values: the value to
  its left, to its right, the default, or one chosen by the simulator?
- **Which ways of combining** numeric values are needed (larger, smaller, mean, or a function given
  by the simulator)?
- **Are rules on the iedges flexible enough** for the biology needed (e.g. TE insertion
  preferences, centromere drive), or will most values set at events need recording?
- **Which nodes simplification must keep:** those where values were recorded, and those where a
  rule was applied at an insertion, or only the first, accepting that a derived value may be lost?
- **What the output records for resuming:** all of the current genomes' annotations (quick to
  resume, but large), or only values that tracing can't find (small, but resuming traces the
  rest)?
- **Transposable elements in founders converted from msprime,** like the microsatellites there:
  each family's copies homologous through a repeat ancestor, with a copy ID for each copy.
