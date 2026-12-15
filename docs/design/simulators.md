(sec_design_simulators)=

# Simulators

**Status: Proposed.** How a forward simulator built on _giglib_ keeps track of the features of
genomes that its processes need (e.g. microsatellites, transposable elements that can still
transpose, centromeres), and how it saves a simulation to a file and resumes it, working out those
features again from the ancestry rather than saving them. Discussion: {issue}`399`. Related:
{ref}`sec_design_recombination_map_nodes` (recombination rates stored on nodes of the graph), and
{ref}`sec_tools_simulation` (the simulators themselves).

**This note builds on {ref}`sec_design_annotations`,** which sets out what annotations mean, how
they are inherited, and when they can be reconstructed after simplification. This note is about
the practical choices of a simulator: which features to keep track of as it runs, at what cost, and
what to save. It uses the same terms: a *feature* (e.g. one microsatellite) is described by an
annotation; an *anchor* is a genome on which a simulator writes facts directly, and a feature's
*node of origin* the genome in which it arose (e.g. a repeat ancestor); *passing down* is carrying
an annotation from parents to child through the iedges, and *tracing* is following a position back
up; and a *record for each genome* is a full copy of an annotation on each current genome (a
materialised annotation, or cache).

## Summary

- **Tracking features is the main constraint on a realistic simulation.** Features that are
  numerous and scattered, with a process of their own that needs to know where each copy is in
  every genome, take memory in proportion to features × genomes.
- **A simulator's record of its features is a cache.** Whatever can be worked out from the
  ancestry needn't be saved: when a saved simulation is loaded, it is worked out again, by
  helpers that are tested against the simulator's own record.
- **Only what can't be worked out is saved**, in metadata under a key of the simulator's own:
  where the features are at their origins, the model's parameters, state held only by the
  simulator, and optionally the state of the random number generator.

## Tracking features

Most of a genome needs no special treatment: it is inherited through iedges. The features that
do need it fall into a few kinds, each with its own options:

| Kind of feature | Examples | How it can be handled |
|---|---|---|
| Numerous, scattered and atomic | Microsatellites, if their changes in length affect nothing else | Not tracked while running: added afterwards, in one pass down the final graph |
| Numerous and scattered, but not atomic | Microsatellites whose length matters | A record for each genome (as `Loci`), or each one found when it is needed (below) |
| Numerous, but mostly inactive | Transposable elements | Only the copies that can still transpose: a record for each genome, or passed down from their nodes of origin every generation |
| Few, and localised | Centromeres, rDNA arrays, large satellite arrays | A record for each genome, which is cheap; their rates come from map nodes (e.g. on the centromere's repeat ancestor) |

Apart from the approximation for copies noted below, the options for each kind give the same
result, so the choice between them is one of memory against time. The cost of a record for each
genome is about 8 GB for 10,000 diploids with 25,000 microsatellites on a 50 Mb chromosome (see
{ref}`sec_design_annotations`), so at that scale microsatellites can be added afterwards, if they
are atomic, or found on demand (below).

(sec_design_simulators_on_demand)=

### Finding a feature on demand

**Status: Investigated** ({issue}`399`): a prototype, not part of _giglib_.

Mutations of features are rare compared with the features: with a slippage rate of $10^{-4}$ per
microsatellite, a generation of 20,000 genomes with 25,000 microsatellites each has about 50,000
events among 500 million microsatellites. So instead of keeping every feature of every genome, a
simulator could choose the events first, and then find only the features that mutate:

1. **Choose the events:** draw their number, e.g. from a Poisson distribution with mean (genomes ×
   features × the highest rate), and for each, a genome and a feature (e.g. "the 7,301st
   microsatellite of the anchor").
2. **Find the feature in that genome,** as finding a block of homology from a guess does
   ({meth}`~giglib.Tables.find_homology_block`): an anchor whose features are known (e.g. the
   grand MRCA of identical founders) plays the part of `u`, the start of the feature in it is the
   position in `u`, and the genome is `v`. A guess at the same position of `v` is traced up and
   corrected until it is homologous. The feature's extent is then found by tracing: a position is
   in it if its lineage ends in the feature's node of origin (its interval of the grand MRCA, or
   its repeat ancestor).
3. **Accept or reject the event:** a feature deleted in that lineage isn't found, and rates that
   depend on its size (e.g. its number of units) are applied by accepting with probability (rate /
   highest rate).

A check on the forward microsatellite simulator found the same start and number of units as `Loci`
for all of 2,000 random (genome, microsatellite) pairs, in each of three cases: from identical
founders (10 kb, 10 diploids, 20 generations), with and without full simplification every 5
generations (170 and 411 µs per query), and from msprime founders (5 Mb, 50 diploids, 2,500
microsatellites, 5 generations; 490 µs per query). So 50,000 events would take 10 to 25 s per
generation in Python, or less with the queries ordered by genome and position, so that they share
more of their traces. It needs:

- **An anchor that simplification keeps,** with every feature: only one set of features, not one
  for each founder, as the anchor needn't be an ancestor of the genome, only share ancestry with
  it.
- **An approximation for copies:** the guess finds one copy of a feature, so the copies of a
  duplicated feature share one feature's rate. That is acceptable for microsatellites, which are
  rarely copied, but not for transposable elements.

**Compared with passing down.** Passing every feature down from its node of origin each
generation costs at least (nodes in the graph) × (features), and keeping its result between
generations gives a record for each genome back. Finding features on demand traces only for each
event, so is cheaper when events are rare compared with features. (This is the exception to the
rule in {ref}`sec_design_annotations` that tracing stays out of the simulation loop: it traces
once per event, not for every feature at every birth.) Passing down is better when the features
are few and all are needed, e.g. the copies of a transposable element that can still transpose,
where it can stop wherever that ability is lost.

**Assessment.** This replaces memory that grows with genomes × features by time that grows with the
number of events. But it is more machinery than a record for each genome, and slower, for a saving
that only matters at large scales, and microsatellites that are atomic can be added afterwards
more simply. So `Loci` is kept for now.

## Saving and resuming a simulation

A GIG saved by a simulator should be enough to resume it ({ref}`sec_design_annotations_resuming`
sets out what resuming needs, as distinct from recovering a simulation's history). This section
proposes how. The simulators can't do it yet: e.g.
`DTWF_microsatellite_sim.run_from_graph()` needs the founders' loci to be given separately, as a
GIG doesn't record them.

### What is saved, and what is worked out again

**Worked out again, not saved:** each current genome's features, e.g. where each microsatellite
is and how many units it has. These are reconstructable annotations (kinds A and B in
{ref}`sec_design_annotations`): they follow from the ancestry, given the annotations on the
anchors. Saving them would duplicate what the graph records, would take space in proportion to
features × genomes, and could disagree with the graph. This answers, for such features, the
question in {ref}`sec_design_annotations` of what an output GIG should contain.

**Saved, as they can't be worked out from the graph:**

- **The annotations on the anchors,** e.g. the microsatellites in the coordinates of the grand
  MRCA. A repeat ancestor made when converting a tree sequence already records which
  microsatellite it is, in its node metadata.
- **The model's parameters,** and the current generation.
- **State held only by the simulator** (kind D in {ref}`sec_design_annotations`), e.g. values
  attached to individuals that have no history.
- **Changes that the arrangement of a genome can't show** (recorded changes, kind C in
  {ref}`sec_design_annotations`), e.g. a copy of a transposable element inactivated by a
  mutation, rather than by being broken up (which its arrangement shows, kind B). These must be
  recorded at nodes that simplification keeps, or moved down, as that note discusses.
- **For resuming exactly,** the state of the random number generator. A NumPy generator's state
  is a dict, so it can be saved as JSON.

These go in the top-level metadata ({attr}`~giglib.Tables.metadata`) under a key of the
simulator's own, which is kept when the tables are copied, simplified and saved, so must be JSON
(see {ref}`sec_design_file_format`). Recombination rates are already stored on map nodes, so they
need nothing extra.

### Working out the features again

There are two ways, which give the same result:

1. **Passing down, from the oldest nodes to the youngest.** Each node's features are worked out
   from its parents' features, carried through its iedges: the helper for carrying an annotation
   through an iedge proposed in {ref}`sec_design_annotations`. This is what the simulator does for
   each child as it runs (in `DTWF_microsatellite_sim._child_loci()`), so it should be the same
   function: one implementation of the rule. It only uses the index of iedges by child, and costs
   about what the simulator spent on its record while running. A node's record can be dropped once
   all the nodes that inherit from it have been done.
2. **Tracing, one feature in one genome at a time,** found on demand (above). This suits finding
   a few features, not all of them, at 0.2 to 0.5 ms for each.

So loading would use the first. For transposable elements, the same pass works, skipping copies
that have lost the ability to transpose. Passing down only from each node of origin instead would
visit only the nodes that carry such copies, but needs an index of iedges by parent on the tables
({issue}`392`).

### Tests

The helpers are worth having only if they are tested, as a simulation that resumes with wrong
features is silently wrong:

- **A round trip:** simulate, save to a file, load, work out the features again, and compare them
  with the simulator's own record for every current genome. They must be identical.
- **Resuming:** continuing from the loaded file gives the same result as continuing the
  simulation in memory, with the same random number generator.
- **After simplification,** both restricted and full, as these remove nodes between the
  anchors and the current genomes.

These are the tests that {ref}`sec_design_performance` asks of any cache: a record kept
between calls gives the same results as working it out again.

## Open questions

- **The anchors must survive simplification.** The grand MRCA is a root, so it is always kept.
  Founders from a tree sequence are removed by full simplification, so the anchors would be the
  repeat ancestors (also roots), or nodes that simplification is told to keep ({issue}`244`).
- **Duplicated features.** A pass from the oldest nodes finds every copy, but stabbing finds one.
  A record for each genome must say how copies are counted: `Loci` assumes one of each locus.
- **What to call the simulator's key** in the top-level metadata, and how to version it, so that
  a file saved by an older simulator is recognised (as SLiM does, under its `"SLiM"` key).

## Steps

1. The helper for carrying an annotation through iedges (step 1 of
   {ref}`sec_design_annotations`), used by the simulator as it runs in place of `_child_loci()`,
   and one that works out the features of given genomes by passing them down from the oldest
   nodes.
2. The microsatellite simulator saves its reference and parameters in the top-level metadata, and
   `run_from_graph()` works out the founders' loci when they aren't given.
3. The tests above.
4. Later, transposable elements, once there is a simulator of them.
