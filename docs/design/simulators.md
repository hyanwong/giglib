(sec_design_simulators)=

# Simulators: tracking features, and saving and resuming

**Status: Proposed.** How a forward simulator built on _giglib_ keeps track of the features of
genomes that its processes need (e.g. microsatellites, transposable elements that can still
transpose, centromeres), and how it saves a simulation to a file and resumes it, working out those
features again from the ancestry rather than saving them. Discussion: {issue}`399`. Related:
{ref}`sec_design_annotations` (how annotations are inherited and reconstructed in general; this
note is about how simulators use them), {ref}`sec_design_recombination_map_nodes` (recombination
rates stored on nodes of the graph), and {ref}`sec_tools_simulation` (the simulators themselves).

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
| Numerous and scattered, but not atomic | Microsatellites whose length matters | A record for each genome (as `Loci`), or each one found when needed, by tracing from a reference genome |
| Numerous, but mostly inactive | Transposable elements | Only the copies that can still transpose: a record for each genome, or traced down from their origins every generation |
| Few, and localised | Centromeres, rDNA arrays, large satellite arrays | A record for each genome, which is cheap; their rates come from map nodes |

The options for each kind give the same result, so the choice between them is one of memory
against time. The cost of a record for each genome is about 8 GB for 10,000 diploids with 25,000
microsatellites on a 50 Mb chromosome (see {ref}`sec_design_annotations`), so at that scale
microsatellites can be added afterwards, if they are atomic, or found on demand (below).

(sec_design_simulators_on_demand)=

### Finding a feature on demand

**Status: Investigated** ({issue}`399`): a prototype, not part of _giglib_.

Mutations of features are rare compared with the features: with a slippage rate of $10^{-4}$ per
microsatellite, a generation of 20,000 genomes with 25,000 microsatellites each has about 50,000
events among 500 million microsatellites. So instead of keeping every feature of every genome, a
simulator could choose the events first, and then find only the features that mutate:

1. **Choose the events:** draw their number, e.g. from a Poisson distribution with mean (genomes ×
   features × the highest rate), and for each, a genome and a feature (e.g. "the 7,301st
   microsatellite of the reference").
2. **Find the feature in that genome,** as finding a block of homology from a guess does
   ({meth}`~giglib.Tables.find_homology_block`): a *reference* genome whose features are known
   (e.g. the grand MRCA of identical founders) plays the part of `u`, the start of the feature in
   it is the position in `u`, and the genome is `v`. A guess at the same position of `v` is traced
   up and corrected until it is homologous. The feature's extent is then found by tracing: a
   position is in it if its lineage ends in the feature's *origin* (its interval of the grand MRCA,
   or its repeat ancestor).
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

- **A reference genome that simplification keeps,** with every feature: only one set of features,
  not one for each founder, as the reference needn't be an ancestor of the genome, only share
  ancestry with it.
- **An approximation for copies:** the guess finds one copy of a feature, so the copies of a
  duplicated feature share one feature's rate. That is acceptable for microsatellites, which are
  rarely copied, but not for transposable elements.

**Compared with tracing down.** Tracing every feature down from its origin each generation
costs at least (nodes in the graph) × (features), and keeping its result between generations gives
a record for each genome back. Finding features on demand pays for each event instead, so is
cheaper when events are rare compared with features. Tracing down is better when the features are
few and all are needed, e.g. the copies of a transposable element that can still transpose, where
it can stop wherever that ability is lost.

**Assessment.** This replaces memory that grows with genomes × features by time that grows with the
number of events. But it is more machinery than a record for each genome, and slower, for a saving
that only matters at large scales, and microsatellites that are atomic can be added afterwards
more simply. So `Loci` is kept for now.

## Saving and resuming a simulation

A GIG saved by a simulator should be enough to resume it (see
{ref}`sec_design_annotations_resuming`). The simulators can't do that yet: e.g.
`DTWF_microsatellite_sim.run_from_graph()` needs the founders' loci to be given separately, as a
GIG doesn't record them.

### What is saved, and what is worked out again

**Worked out again, not saved:** each current genome's features, e.g. where each microsatellite
is and how many units it has. These follow from the ancestry, given where the features are at
their origins. Saving them would duplicate what the graph records, would take space in
proportion to features × genomes, and could disagree with the graph.

**Saved, as they can't be worked out from the graph:**

- **The features at their origins** (the *reference*), e.g. the microsatellites in the
  coordinates of the grand MRCA. A repeat ancestor made when converting a tree sequence already
  records which microsatellite it is, in its node metadata.
- **The model's parameters,** and the current generation.
- **State held only by the simulator** (kind D in {ref}`sec_design_annotations`), e.g. values
  attached to individuals that have no history.
- **Changes that the arrangement of a genome can't show** (kind C in
  {ref}`sec_design_annotations`), e.g. a copy of a transposable element that has permanently
  lost the ability to transpose. These must be recorded at nodes that simplification keeps.
- **For resuming exactly,** the state of the random number generator. A NumPy generator's state
  is a dict, so it can be saved as JSON.

These go in the top-level metadata ({attr}`~giglib.Tables.metadata`) under a key of the
simulator's own, which is kept when the tables are copied, simplified and saved, so must be JSON
(see {ref}`sec_design_file_format`). Recombination rates are already stored on map nodes, so they
need nothing extra.

### Working out the features again

There are two ways, which give the same result:

1. **A pass from the oldest nodes to the youngest.** Each node's features are worked out from
   its parents' features, mapped through its iedges. This is what the simulator does for each
   child as it runs (in `DTWF_microsatellite_sim._child_loci()`), generalised to any iedges, so
   it should be the same function: one implementation of the rule. It only uses the index of
   iedges by child, and costs about what the simulator spent on its record while running. A
   node's record can be dropped once all the nodes that inherit from it have been done.
2. **One feature in one genome at a time,** found on demand (above). This suits finding a few
   features, not all of them, at 0.2 to 0.5 ms for each.

So loading would use the first. For transposable elements, the same pass works, skipping copies
that have lost the ability to transpose. Tracing down from each origin instead would visit only
the nodes that carry such copies, but needs an index of iedges by parent on the tables
({issue}`392`).

### Tests

The helpers are worth having only if they are tested, as a simulation that resumes with wrong
features is silently wrong:

- **A round trip:** simulate, save to a file, load, work out the features again, and compare them
  with the simulator's own record for every current genome. They must be identical.
- **Resuming:** continuing from the loaded file gives the same result as continuing the
  simulation in memory, with the same random number generator.
- **After simplification,** both restricted and full, as these remove nodes between the
  reference and the current genomes.

These are the tests that {ref}`sec_design_performance` asks of any cache: a record kept
between calls gives the same results as working it out again.

## Open questions

- **The reference must survive simplification.** The grand MRCA is a root, so it is always kept.
  Founders from a tree sequence are removed by full simplification, so the reference would be
  the repeat ancestors (also roots), or a reference node that simplification is told to keep
  ({issue}`244`).
- **Duplicated features.** A pass from the oldest nodes finds every copy, but stabbing finds one.
  A record for each genome must say how copies are counted: `Loci` assumes one of each locus.
- **What to call the simulator's key** in the top-level metadata, and how to version it, so that
  a file saved by an older simulator is recognised (as SLiM does, under its `"SLiM"` key).

## Steps

1. A helper that maps a node's features to a child through its iedges, generalising
   `_child_loci()`, used by the simulator as it runs, and one that works out the features of
   given genomes in a pass from the oldest nodes.
2. The microsatellite simulator saves its reference and parameters in the top-level metadata, and
   `run_from_graph()` works out the founders' loci when they aren't given.
3. The tests above.
4. Later, transposable elements, once there is a simulator of them.
