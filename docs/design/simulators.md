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

(sec_design_simulators)=

# Simulators

**Status: Proposed.** How a forward simulator built on _giglib_ keeps track of the features of
genomes that its processes need (e.g. microsatellites, transposable elements that can still
transpose, centromeres), at what cost in time and memory, and how it saves a simulation to a file
and resumes it, working out those features again from the ancestry rather than saving them.
Discussion: {issue}`399`. Related: {ref}`sec_design_recombination_map_nodes` (recombination rates
stored on nodes of the graph), and {ref}`sec_tools_simulation` (the simulators themselves).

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
- **Passing a record down at each birth is cheap in time,** if it is vectorised, but its memory
  can be large; finding features only when they are needed, or adding them afterwards, saves the
  memory where the model allows.
- **A simulator's record of its features is a cache.** Whatever can be worked out from the
  ancestry needn't be saved: when a saved simulation is loaded, it is worked out again, by
  helpers that are tested against the simulator's own record.
- **Only what can't be worked out is saved:** the annotations on the anchors, in the anchors'
  own node metadata; the model's parameters and random seed, in a provenance record of each run,
  which the simulator reads back when resuming ({issue}`435`); and state held only by the
  simulator, in the metadata of the nodes or individuals it belongs to.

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
result, so the choice between them is one of memory against time. A record for each genome of
25,000 microsatellites takes about 8 GB for 10,000 diploids
({ref}`below <sec_design_simulators_memory>`), so at that scale microsatellites can be added
afterwards, if they are atomic, or found on demand (below).

### A record for each genome

Keeping a record of an annotation on each genome is not an obligation, but a choice made for each
kind of annotation by each simulator. **Only the current genomes need a copy,** besides the
anchors: in a forward simulation, a genome's copy can be dropped as soon as it can no longer be a
parent (e.g. once the next generation is born), whether or not simplification keeps its node, as
tracing starts from the anchors and recorded changes, not from ancestors' copies. So with
non-overlapping generations, a simulator holds copies for at most the parents and the children
being born.

**Passing a record down is cheap in time.** It doesn't need {meth}`~giglib.Tables.find_homology`,
or any tracing: the child's annotation is made from its parents' through the iedges that the
simulator has just made for it. For each iedge, the parent's intervals within it are found by
bisection, taken as a slice, shifted into the child's coordinates (and reversed through an
inversion), and the slices joined, with adjacent intervals of the same value merged. That is a few
numpy operations per iedge, plus a copy of the child's intervals, much as the microsatellite
simulator's `Loci` already does at every birth (by joining slices of the parents' arrays at the
crossover). With 25,000 microsatellites on a 50 Mb chromosome, that copy takes tens of µs, against
about 1 ms to place a crossover. So the cost is small, provided that:

- **Carrying is vectorised:** a slice per iedge, never a Python loop over intervals.
- **Rules look annotations up directly,** e.g. whether a proposed break is in an excluded region,
  by bisection, rather than building a list of excluded intervals for every crossover (or the list
  is built once per genome, and reused for all its meioses).
- **Tracing stays out of the simulation loop.** It costs about as much as finding homology, or
  more, so is for genomes that aren't current, and for tests. The exception is tracing once for
  each rare event, rather than for every feature at every birth (see
  {ref}`sec_design_simulators_on_demand`).

(sec_design_simulators_memory)=

### Memory

At 10,000 diploids, two generations are 40,000 haploid genomes. With 25,000 microsatellites on a
50 Mb chromosome, that is a billion microsatellites in all. `Loci` is compact, as every genome has
the same loci in the same order: two `int32` values per microsatellite, about 8 GB. A general
annotation can't share a layout between genomes, as copies and deletions make them differ: stored
as alternating runs of repeat and background, it takes about 16 GB with two `int32` values per run
(e.g. storing only where the value changes, as each run ends where the next starts), or 48 GB with
three `int64` values per run. These are rough estimates, not measurements: extra kinds,
orientations, metadata and indexes add more. Sparse kinds, such as a centromere or a recombination
map, cost little.

Dense annotations needn't be copied in full at every birth. A later optimisation could share
unchanged blocks of intervals between parents and children, with recombination and rearrangements
splicing or reversing blocks, and changes making only the blocks they affect; totals of lengths and
rates over blocks could then also support sampling. Keeping blocks balanced, fragmentation,
bookkeeping and Python's overheads make this a substantial piece of work, so it should be
benchmarked before it is adopted, and efficient structures such as `Loci` kept while alternatives
are investigated, rather than assuming that a general annotation must replace them straight away.

### Looking up one place, or choosing among all features

Checking whether a crossover can happen asks about one proposed place. A model of mutations on
particular features (e.g. microsatellites) instead asks which of all the eligible features should
mutate. These are different computations:

```{code-cell}
:tags: [hide-input]

# Illustrative feature tracks, not a sampled genome.
import matplotlib.pyplot as plt

from giglib.tools import viz

features = {"repeat arrays": ([12, 37, 62, 86], [18, 45, 66, 94])}
fig, axes = plt.subplots(2, 1, figsize=(8, 3.6))
for ax in axes:
    viz.plot_genome(100, features, ax=ax, colours={"repeat arrays": "goldenrod"}, legend=False)
axes[0].set_title("Looking up one place: what is at a proposed position?")
axes[0].axvline(40, color="tab:red", linestyle=":", linewidth=2)
axes[1].set_title("Choosing among all features: which should mutate?")
for p in [15, 41, 64, 90]:
    axes[1].axvline(p, color="tab:green", linestyle=":", linewidth=1.5)
fig.tight_layout();
```

If feature $i$ mutates at rate $\mu_i$, the total rate is $M=\sum_i\mu_i$, and when a mutation
happens, it is on feature $i$ with probability $\mu_i/M$. Looking up one place at a time doesn't
choose from this distribution efficiently. A list of the features with the running total of their
rates, a shared index, or rejection sampling can.

In rejection sampling, positions are proposed uniformly at random, and rejected unless they are in
an eligible feature. If a fraction $f$ of positions is eligible, it takes $1/f$ proposals on average
to accept one. This chooses features in proportion to their lengths, not equally, so for a feature
of length $l_i$ and rate $\mu_i$, accepting with a probability proportional to $\mu_i/l_i$ corrects
this (up to a suitable bound). The overall rate of events must also be right (e.g. by thinning a
Poisson process of proposals made at a higher rate). This may be worthwhile when events are rare
compared with births, but is expensive if eligible features are sparse or tracing goes far back.
Choosing the events first, and then finding each chosen feature by tracing, is another way
(below).

(sec_design_simulators_on_demand)=

### Finding a feature on demand

**Status: Proposed** ({issue}`410`; investigated in {issue}`399`), with a prototype that isn't
part of _giglib_.

Mutations of features are rare compared with the features: with a slippage rate of $10^{-4}$ per
microsatellite, a generation of 20,000 genomes with 25,000 microsatellites each has about 50,000
events among 500 million microsatellites. So instead of keeping every feature of every genome, a
simulator could choose the events first, and then find only the features that mutate:

1. **Choose the events:** draw their number, e.g. from a Poisson distribution with mean (genomes ×
   features × the highest rate), and for each, a genome and a feature (e.g. "the 7,301st
   microsatellite of the anchor").
2. **Find the feature in that genome,** by searching from a guess
   ({meth}`~giglib.Tables.find_homology_block`, {ref}`sec_design_finding_homology_uses`): an anchor whose features are known (e.g. the
   default homology root of identical founders) plays the part of `u`, the start of the feature in it is the
   position in `u`, and the genome is `v`. A guess at the same position of `v` is traced up and
   corrected until it is homologous. The feature's extent is then found by tracing: a position is
   in it if its lineage ends in the feature's node of origin (its interval of the default homology root, or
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
event, so is cheaper when events are rare compared with features: the exception to tracing staying
out of the simulation loop (above). Passing down is better when the features are few and all are
needed, e.g. the copies of a transposable element that can still transpose, where it can stop
wherever that ability is lost.

**Assessment.** This replaces memory that grows with genomes × features by time that grows with the
number of events. But it is more machinery than a record for each genome, and slower, for a saving
that only matters at large scales, and microsatellites that are atomic can be added afterwards
more simply. So `Loci` is kept for now.

### Microsatellites and transposable elements

**Crossovers can reasonably be allowed in microsatellites** (the forward microsatellite simulator
allows them, {issue}`399`): there is no need to exclude them just because they are repeats. A
crossover between alleles of different lengths can change the number of repeats in the child,
depending on how chains of homology are made through the array (see
{ref}`sec_design_recombination_stabbing`). But this is not replication slippage, the main way in which
microsatellites change length, and doesn't reproduce how often slippage happens or how that depends
on length. **So slippage also needs a mutation process of its own,** which expands and contracts
arrays at their own rates, and so an annotation that says which material is a microsatellite
locus, and its unit length, so that the process can choose loci in proportion to their rates (e.g.
with a list of loci, or another index for sampling, especially for rates that depend on length).
Neutral mutations of the sequence can be added afterwards, but if interruptions of repeats affect
how the ancestry is generated, they must be modelled during the simulation (as mutations of the
sequence, or a recorded approximation to their effects).

**`Loci` is a cache, which could be replaced by annotations.** The microsatellites and centromere
of the {ref}`forward microsatellite simulator <sec_tools_simulation_microsatellites_forward>` are
kept as simulator state (`Loci`), a cache of what the GIG gives: each locus has an *anchor*, an
interval of a node at time +inf that every copy of it descends from, recorded in the node's
metadata, so the loci of any genome can be worked out again by tracing down from the anchors
({func}`~giglib.tools.simulation.microsatellites_forward.microsatellite_loci`, {issue}`410`). As
annotations, they could also give copy number.

**To place new insertions of transposable elements efficiently,** a simulator could keep an index
of only the copies that may be active, and reconstruct inactive fragments and family ancestry
afterwards. If inactive copies can become active again, or matter for NAHR or selection, the model
must still be able to get at the information it needs.

(sec_design_simulators_tes)=

### A simulator of transposable elements

**Status: Implemented** ({issue}`412`), as `DTWF_TE_sim` and `DTWF_TE_mark_sim`
({ref}`sec_tools_simulation_transposable_elements`), with a benchmark of the two in the findings
of `evaluation/README.md`

A first model of transposable elements, as two forward simulators with different rules for which
copies can still transpose, which also test keeping simulator state as a cache that can be rebuilt
from the GIG ({issue}`410`). They share:

- **Founders:** one chromosome, with a few copies of one family. The family has its own node at
  time +inf, its *node of origin*, whose genome is the family's consensus element (positions 0 to
  $L$). Each copy in a founder inherits from it, in either orientation, so all copies are
  homologous, as the units of a centromere are through their repeat ancestor. Copies in founders
  converted from data can be connected to it in the same way. (Several related families are
  discussed {ref}`below <sec_design_simulators_te_families>`.) The founders all inherit their
  genomes from one *founder genome*, whose copies inherit from the node of origin, so each founder
  has one iedge however many copies there are, and the early generations are fast.
- **No unequal crossovers between copies from homology alone:** two positions are homologous
  through their most recent common ancestor, so once a copy's allelic lineages meet, that is
  where it is homologous to them, and its homology with other copies (through the node of origin)
  is no longer found. With the founder genome, the founders' allelic copies meet in it at once,
  so a founder copy that both genomes still have never crosses over unequally. (When each
  founder inherited each copy straight from the node of origin, they could, but only until the
  copies' lineages coalesced, a few $N$ generations.) A copy that has no allelic copy in the
  other genome (e.g. as that genome's was excised) is still homologous to its other copies,
  through the node of origin, so where `min_chain_length` is shorter than the element, it can
  cross over unequally with them. A new copy keeps its homology with its source copy, through
  the parent it was made in. So apart from these cases, unequal crossover between copies (e.g.
  between Alu elements) needs an explicit rule, as part of ectopic exchange (see *Later*,
  below), with a rate of its own: pick two copies from the cache and a position in the element,
  map it into both through the node of origin, and cross over there.
- **Transposition (copy-and-paste):** in each meiosis, each competent copy makes a new copy with a
  given probability, inserted at a uniformly random position in a random orientation, with
  iedges to the source copy in the parent.
- **The cache:** the simulator keeps what it needs about the current genomes only, updated from
  each child's planned segments in `plan_inheritance()`, and the parents' entries are dropped once
  their children are added. It needs no tracing while the simulation runs.
- **Rebuilding:** when resuming a simulation, or in a test, the cache is worked out again from the
  GIG alone, by tracing *down* from the node of origin, once ({meth}`~giglib.Graph.trace_down`, using
  the index of iedges by parent that a {class}`~giglib.Graph` builds). The node of origin records the
  family's name in its metadata, and its genome is the element, so the founders' copies need nothing
  more. Tests check that the rebuild equals the cache, after simulating and after simplifying.

#### Repair by recombination

In the first simulator (`DTWF_TE_sim`), a copy is competent if it is a whole copy of the element, in
one orientation (its interval maps without gaps onto the whole genome of the node of origin), and
**none of its positions has a mutation on its path back to the node of origin.** So a crossover
between two copies at the same place, each broken by a mutation in a different part, can make a
competent copy again: dead copies are *resurrectable*.

- **What it keeps:** every unmutated piece of the element in each current genome, from dead copies
  as well as competent ones, as any of them might be repaired. So the cache holds fragments, each
  with the part of the element it is (a start, a length, an offset within the element, and an
  orientation), and a genome's competent copies are only some of its entries.
- **Mutations during the run:** every unmutated position of the element can be hit, at a rate
  $\mu$ per position (mutations at positions already mutated make no difference, so needn't be
  simulated).
- **Rebuilding:** trace the whole element down from the node of origin, leaving out each position
  from the node where it is mutated. The rule only depends on what happened to each position,
  which is what simplification keeps (where each position came from, and the mutations on its
  path), so this gives the same copies after simplification.
- **Which copies can jump, as it runs:** the cache holds pieces, not copies, so the competent
  copies are those whose pieces tile the whole element in one orientation, worked out for each
  child as it is planned (and so for the current generation at any time). This is work at every
  birth, over all of a genome's pieces, where the second simulator has the answer already, so
  transposition costs more here as dead copies accumulate. How much more is to be measured
  ({ref}`below <sec_design_simulators_tests>`).
- **Cost:** the cache, and the rebuild, grow with all the element's material, dead or alive. Most
  copies of a real family are dead (e.g. about a million copies of Alu, of which only a few are
  active), so this suits small simulations, and testing.

#### A faster alternative: once dead, always dead

The second simulator (`DTWF_TE_mark_sim`) keeps only the competent copies (start and orientation).
A copy is competent if every piece of it descends from a competent copy in a parent, and it isn't
mutated, so a copy that dies stays dead, and a crossover between two competent copies at the same
place leaves a competent copy. This rule is about the history of each copy as a whole, so the
ancestry and mutations alone can't give it after simplification, which doesn't keep which nodes
held a whole copy, or when a copy was split. So **the simulator records each death in the GIG, as
a mark** (a mutation row that changes no base, see {ref}`sec_design_mutations_marks`) **at the
copy's activity site**, the position of its first base. Wherever a child inherits the activity
site of a parent's competent copy, but the copy is no longer competent (mutated, broken by an
insertion, or by a crossover with part of a dead copy), the activity site is marked, on the child.
A mutation is also recorded where it falls.

- **The rule, as it can be read from the GIG:** a copy is competent exactly when its activity site
  has no mark on its path back to the node of origin. The activity site of any copy comes from a
  single lineage, so two dead copies can't make a competent one: dead copies aren't
  resurrectable.
- **Mutations during the run:** only those in competent copies affect the ancestry, so only they
  are simulated: each competent copy is hit with probability $1 - e^{-\mu L}$ in each meiosis, for
  an element of length $L$. Other mutations can be added afterwards, but not on the stretches of
  branch where a copy was competent.
- **Rebuilding:** trace only the activity sites down from the node of origin (one position for each
  copy), stopping at marks. Marks are moved down by simplification, or removed where no sample
  inherits them, as for other mutations, so this gives the same copies after simplification, with
  no metadata, node flags or extra nodes kept.
- **What it keeps:** only competent copies, and a competent copy is always a whole, intact element,
  so each entry in the cache is just a start and an orientation, and never a fragment.
- **Which copies can jump, as it runs:** the cache is exactly the competent copies, so no work is
  needed to find them.
- **Cost:** the cache and the rebuild grow only with the competent copies. This saves memory as
  well as time: one small entry for each competent copy, rather than an entry for every unmutated
  fragment of every copy, dead or alive, as in the first simulator.

#### Every copy, dead or alive

Both simulators keep only what their rules need, so **every copy of the family, fragments and dead
copies included, is found from the graph,** which records all of them through their shared node of
origin. Two directions suit two questions, and both leave the simulator's state alone:

- **One genome, tracing up** (e.g. to draw its copies, or count them): the homology between the
  genome and the node of origin ({meth}`~giglib.Graph.find_homology`, which traces intervals up the
  graph), which gives each piece of the genome that descends from the element, with the part of the
  element it came from and its orientation. {func}`~giglib.tools.features.painted` does this, taking
  the nodes of origin as its "founders", and gives the pieces ready for
  {func}`~giglib.tools.viz.plot_genome`. Its `first_mrca` mode finds every copy in the genome, the
  paralogous copies of one insertion included, as they are homologous to the same part of the
  element. The cost is one search over that genome's ancestry, whatever the size of the population,
  so this suits a handful of genomes.
- **The whole current population, tracing down** (e.g. to count copies per genome over time, or to
  draw the family's history): trace the element down from the node of origin
  ({meth}`~giglib.Graph.trace_down`), keeping everything, which gives every piece of the element in
  every genome it reaches, in one pass, sharing the work between genomes (each ancestral branch is
  visited once, rather than once for each descendant). Its cost grows with all the material that
  descends from the node of origin, across the whole graph, which for a real family is a large part
  of it (Alu is about 10% of a human genome), so this is for occasional use, not every generation.

**Live against all** is then the competent copies (the cache, or the rebuild) against these. A
plot can show each genome's copies with the competent ones marked, and the counts of each over the
generations show transposition against the accumulation of dead copies.

#### Comparing and combining the two

**The two can be combined:** some causes of death can be permanent, while others can be repaired.
E.g. a copy can be *silenced* (by the host, or a gene that evolves to suppress the family), which
marks its activity site, in either simulator. In the first, mutations elsewhere in a copy can still
be repaired by recombination, but a silenced copy can't: a copy's identity is its activity site,
so a copy repaired by recombination takes its activity site, and its fate, from one of the copies
it is made from. Marks have a flag of their own as well as {data}`~giglib.MUTATION_IS_MARK` (one of
the bits 16-31 for tools, listed in {ref}`sec_tools`), so that the rebuild can tell them from any
other marks.

| | Repair by recombination (`DTWF_TE_sim`) | Once dead, always dead (`DTWF_TE_mark_sim`) |
|---|---|---|
| A copy is competent if | it is whole, and none of its positions is mutated since the node of origin (or its activity site silenced) | its activity site has no mark since the node of origin |
| Are dead copies resurrectable? | yes, by a crossover with another copy | no |
| The cache holds | every unmutated piece of the element, dead or alive (fragments) | the competent copies (each a whole element) |
| Which copies can jump | worked out from the pieces at each birth | the cache, as it stands |
| The rebuild traces | the whole element, leaving out mutated positions | the activity sites, stopping at marks |
| Records in the GIG | the mutations (and marks for silencing) | the mutations, and a mark for each death |

**The two rules give different dynamics, not only different costs.** In the second, a crossover
between a competent copy and an allelic copy that is dead (mutated elsewhere) kills the child's
copy, while in the first the child's copy stays competent if it doesn't inherit the mutated part.
In the benchmark (`evaluation/te_simulators.py`), with the same parameters, competent copies per
genome rose slowly in the first and fell in the second, so the first is not just a slower version
of the second, and the choice between them is a modelling choice as well as one of cost.

(sec_design_simulators_te_families)=

#### Families related by a tree

- **Subfamilies in one GIG:** families related by a tree (e.g. the subfamilies of Alu) can be in
  the same GIG. Their nodes of origin are then at finite, very old times, each inheriting from an
  ancestral node of origin, with the differences between their consensus sequences as indels and
  mutations. Only the topmost is at +inf, so copies of different subfamilies are homologous
  through their common ancestor.
- **Displaying:** such old nodes can be cut off when displaying a GIG.
- **Reusing a family tree:** one built once could be grafted onto the founders of each simulation.
- **Keeping nodes of origin:** they are anchors, so simplification must keep them even where they
  aren't branch points. A node of origin at +inf is a root, which is always kept (as are map nodes,
  which so far are only roots), but one with a parent isn't: it needs the option to keep nodes by
  their flags, proposed in {issue}`244`, with nodes of origin flagged.

(sec_design_simulators_te_selection)=

#### Excision and selection: containing copy number

**Status: Implemented** ({issue}`412`, step 5): exact excision, and viability selection on $n_c$ through a `parent_weights()` hook in the DTWF base class. Footprints, $u_n$, and selection on $n$ rather than $n_c$ are still to do.

Without excision or selection, copy number only grows: in the benchmarks, competent copies per
genome rose from 200 to 256 in 30 generations. There is a body of theory on what contains it, from
B. and D. Charlesworth, C. Langley and colleagues {cite:p}`charlesworth1983population,charlesworth1986evolution,langley1988role`, reviewed by
{cite:t}`charlesworth1989population`. The simulators should follow its terms and parameters, so that they are
familiar to people in the field, and so that their results can be checked against its predictions
(see the discussion in {issue}`412`; the notation below is to be checked against the papers).

| The theory | Meaning | In the simulators |
|---|---|---|
| $u$ | transposition rate, per element per generation | `transposition_rate` |
| $v$ | excision rate, per element per generation | `excision_rate` (proposed) |
| $n$, $\bar n$ | insertions (copies, dead or alive) per (diploid) individual, and its mean: the burden that selection acts on | all copies, from the first simulator's pieces, or a record of every copy (later) |
| $n_c$ | competent copies per individual: those that can transpose or be excised | counted from the cache |
| $w_n$ | fitness of an individual with $n$ insertions | `fitness` (proposed) |
| $u_n$ | a transposition rate that depends on $n$ (self-regulation) | `transposition_rate` as a function of $n$ (later) |

**Two counts, which the classic models don't need to tell apart,** as every element in them is
active ($n_c = n$). Here copies die (by mutation or silencing), so transposition and excision
depend on the competent copies $n_c$, while the burden of insertions (genes disrupted, ectopic
pairing) comes from all of them, $n$. Keeping the two apart matters more as the model grows (e.g.
dead copies that still pair ectopically).

**The transposition rate is already $u$.** Each competent copy passed on to a child makes a new
copy with probability `transposition_rate`, so the expected copies per genome grow by a factor of
$1 + u$ each generation, as in the theory. One difference: a copy only transposes in the meioses
that pass it on, so a new copy starts on the same haplotype as its source, rather than anywhere in
the individual's two genomes. This links new copies to their sources at first, which matters little
when insertion sites are random and recombination is free, but may matter in small genomes.

**Excision** ($v$): in each meiosis, each competent copy passed on is removed from the child's genome
with probability `excision_rate` (the excision of a DNA transposon, which needs its own transposase,
so only competent copies are excised; retrotransposons have $v \approx 0$).

- **In the GIG,** excision is a deletion: the child's planned segments leave out the copy's
  interval, so no iedge covers it. Nothing else needs recording, and both caches drop the copy (or,
  in the first simulator, its pieces). The rebuild stays exact, after simplification too, as deleted
  positions just don't descend to the child.
- **Exact excision first,** leaving nothing behind. A *footprint* (a few positions of the copy, or
  its target-site duplication, left in place) is an option for later, as a short insertion.
- **Cut-and-paste transposition** (the copy moving, rather than being copied) is then an excision
  and a transposition of the same copy in the same meiosis, which can be an option of the same
  simulators.

**Selection** ($w_n$):

- **Where it acts:** in parent choice, as in SLiM's Wright–Fisher models: each parent is chosen,
  independently, from the individuals of the parental generation with probability proportional to
  its fitness $w_n$, rather than uniformly. In a Wright–Fisher model this is viability selection,
  as in the theory: the parents are distributed as the survivors of selection would be, mating at
  random. (Fecundity selection, on mating pairs, would be a different model.) Each individual's fitness is worked out once per
  generation, from the cache, before any child is planned, so the meioses of a generation stay
  independent. This needs a hook in the DTWF base, giving the weights of the parents (uniform by
  default), which the microsatellite simulator could use too.
- **What fitness counts:** $n$, all the insertions, is the right count, but the caches only give
  $n_c$ directly: counting dead copies too would need their positions (a crossover splits a
  parent's copies between its children, so a count alone can't be inherited), which the second
  simulator was designed not to keep. Genome length is free (each child's length is known when
  its genome is planned), and with one family and no other changes in length it is the founders'
  length plus $L$ for each copy gained, dead or alive (partial pieces in proportion), so it stands
  in for $n$. So fitness is a function of both $n_c$ and the genome length (implemented), giving
  selection on transposition, on all insertions, or on bulk DNA. Exact counts of all copies can
  still be found from the GIG afterwards, with {func}`~giglib.tools.annotations.descent`.
- **The fitness function** is given by the user, as a function of $n$. A stable equilibrium needs
  log fitness to decline faster than linearly with $n$ (synergistic epistasis), or $u_n$ to fall
  with $n$. A form whose equilibrium is easy to predict is
  $w_n = \exp(-a n - b n^2 / 2)$: if, as in the theory, $\Delta \bar n \approx \bar n (u - v) +
  V_n \, \partial \ln \bar w / \partial \bar n$, with the variance $V_n \approx \bar n$, then at
  equilibrium $u - v \approx a + b \bar n$, so $\hat n \approx (u - v - a) / b$. This holds only
  under the theory's approximations: many possible insertion sites, each rarely occupied, so that
  copy number is about Poisson-distributed ($V_n \approx \bar n$); weak selection; and little
  linkage disequilibrium between copies. A test should keep to them (e.g. a long genome, and free
  recombination between copies), and the departures from them (e.g. new copies linked to their
  sources, above) are themselves worth measuring.
- **Selection on genome length** (e.g. against the cost of extra DNA) is another option, as each
  child's length is already known.

**Tests and benchmarks:**

- **The caches still equal their rebuilds,** with excision, after simplification too.
- **Excision without transposition** removes copies as expected: the mean number of competent
  copies falls by a factor of about $1 - v$ per generation.
- **The equilibrium:** with no inactivation (mutation rate and silencing rate 0), $u > v$, the
  fitness above, and a population large enough for selection to be effective ($N b$ well above 1),
  the mean copy number settles near $\hat n$. A check of the model as a whole, and of how far the
  differences above (linkage to the source copy) matter.
- **Cost:** a generation's fitnesses take time in proportion to the population size, from the
  caches, so they should add little to the time per birth.

**First results** (`evaluation/theory/te_equilibrium.py`, `DTWF_TE_mark_sim` with $u = 0.1$, $v = 0.02$,
$a = 0$, $b = 0.008$, a 20 kb genome, 200 diploids): the mean copy number settles at about 5.8 per
individual, not the predicted 10, as the variance is about 1.5 times the mean, not equal to it. The
reasons, and checks against an exact result, are in {ref}`sec_design_simulators_te_theory` below:
in short, selection sets the variance, not the mean, and both linkage and new copies starting in
the same genome as their source raise the variance above the mean.

**Later:** a transposition rate $u_n$ that depends on copy number (self-regulation,
{cite:t}`charlesworth1986evolution`), silencing that can be reversed (activity, as distinct from competence), silencing by
insertion into piRNA clusters (the *trap model*, {cite:t}`kofler2019dynamics`), several families, preferences for insertion sites (in the theory, a finite number of
sites that can be occupied), and ectopic exchange between copies (non-allelic homologous
recombination, whose cost grows with about $n^2$, {cite:t}`langley1988role`), which would also produce
rearrangements.

(sec_design_simulators_te_unlinked)=

#### The rest of the genome: unlinked copies

**Status: Implemented** ({issue}`421`), with dead copies in the pool dropped (keeping them is not
implemented), as the `pool_copies` and `focal_share` parameters of both TE simulators.

TEs move between chromosomes, so a simulation of one chromosome misses the copies elsewhere in
the genome, which transpose into it and which its copies transpose to. Simulating the whole genome,
with crossovers on every chromosome ({issue}`421`), is exact but costly. An approximation is to
simulate one *focal* chromosome in full, as now, and to keep the copies in the rest of the genome
without their physical locations: as **unlinked copies**, each inherited independently of the
others and of the focal chromosome, as if on a chromosome of its own, with no crossovers between or
within them.

- **This is the classic model.** The theory {cite:p}`charlesworth1983population` assumes many
  insertion sites, each rarely occupied, with free recombination between copies. The unlinked
  copies follow it exactly, and the focal chromosome adds linkage (new copies near their sources,
  one crossover per meiosis). So a run with the pool alone (`focal_share=0`, and the founders'
  copies in the pool) should give the theory's equilibrium, $\hat n \approx (u - v - a) / b$, if
  copy number is about Poisson-distributed.
- **In the GIG,** the unlinked copies of each genome are laid end to end in **the pool**: one extra
  chromosome (with ID 1, the focal chromosome being 0), which is only a container, not a real
  chromosome. The copies in it are in no particular order: a position in the pool says which copy,
  and where in the copy, not where the copy is in the genome. The simulators name its ID with a
  constant, `POOL`, not a bare 1, which readers could take for the usual first chromosome. One pool is
  needed, not a chromosome for each copy, as the core's indexes hold an entry for each node and
  chromosome ID, so a chromosome for each copy would take memory in proportion to nodes × copies.
- **Inheritance:** in each meiosis, each unlinked copy of each of the parent's two genomes is passed
  on with probability 1/2, independently; the child's pool holds those of the first genome, in
  their order, then those of the second. Each run of copies adjacent in a parent's genome is one
  iedge, so a birth adds about one iedge for every two unlinked copies passed on.
- **Transposition:** a competent copy, on either chromosome, makes a new copy as now (after the
  crossover, in the chromosome the child inherits: see the assumption below), which lands on
  the focal chromosome with probability $f$ (`focal_share`), e.g. its share of the genome's length
  (50 Mb out of 3 Gb), at a uniformly random position, and otherwise is added to the end of the
  child's pool. The new copy's iedge goes to its source, so it can join the focal chromosome and
  the pool, as the core allows. The rest of the genome has no length of its own: a genome's length
  is its focal chromosome and its pool.
- **Dead copies** in the pool can never come back to life, as nothing recombines there, in
  either simulator. So they are dropped, which keeps the pool, and the iedges it adds, in
  proportion to the competent copies, which in a real family are few; so the rules of the two
  simulators are the same there. (Keeping them, for the genealogy of every copy, or a count of
  them, for selection on all copies, would be options.)
- **What else works unchanged:**
  - The homology of all copies is through the node of origin, as now.
  - Crossovers are only placed on the focal chromosome, so the crossover base needs only to ignore
    the pool, rather than supporting several chromosomes.
  - The caches are rebuilt by tracing down from the node of origin, which follows copies onto
    the focal chromosome or into the pool (`competent_copies`, `element_pieces` and `unmarked_copies`
    take the chromosome to return).
  - {meth}`~giglib.Graph.tree_below` gives the genealogy of every copy, in the pool or not.
  - The host genealogy of the focal chromosome, from `keep_intervals(..., align_coordinates=True)`
    on the default homology root, leaves the pool out, as it doesn't descend from the root.
- **What it leaves out:** linkage between copies outside the focal chromosome (e.g. copies near
  each other on another chromosome), crossovers between copies there (ectopic exchange, or the
  repair of dead copies), and any structure of the rest of the genome. Simulating several
  chromosomes in full ({issue}`421`) remains the exact alternative, if these turn out to matter.

(sec_design_simulators_te_theory)=

#### Checks against theory: why copy number is below the classic prediction

**Status: Implemented** (`evaluation/theory/`).

- **Selection sets the variance, not the mean.** Each generation, transposition and excision add
  about $(u - v)\,\bar n$ copies per individual, and selection (fitness $e^{-a n - b n^2/2}$, with
  $a = 0$) removes about $b\,\bar n\,V_n$. At equilibrium the two balance, so $V_n \approx (u - v)/b$,
  whatever the mean, which is then $\bar n = V_n / r$, where $r = V_n / \bar n$. The classic
  $\hat n = (u - v)/b$ is the case $r = 1$, for a Poisson distribution: anything that raises the
  variance above the mean lowers the mean in proportion.
- **New copies start alongside their source.** This is an **assumption of the model**: transposition
  happens after segregation, in the chromosome the child inherits, so a new copy is made in the
  genome that carries its source, and a copy passed on arrives in the gamete with any copy made from
  it. (Transposition earlier, e.g. in the parent's genome before meiosis, would give other results,
  below; which timing fits a family is a biological question, and comparing them is future work.)
  So the copies of a gamete are correlated, until they assort independently in later generations, and transposition,
  which happens most in individuals with the most copies, keeps correlating them. This needs no
  linkage, and grows with $u$. For unlinked copies (those in the pool), each of a parent's copies
  gives a gamete $c$ copies (0, 1 or 2), independently, so with no selection
  $r' = \mathrm{Var}(c)/E(c) + E(c)\, r$, which settles at $\mathrm{Var}(c)/(E(c)(1 - E(c)))$: 1
  only if no copy can give two (e.g. $u = 0$), 1.08 at $u = 0.02$, $v = 0.004$, and 1.39 at
  $u = 0.1$, $v = 0.02$. (If a new copy went into the parent's other genome instead, reaching the
  gamete independently of its source, about half of this excess would remain, as transposition
  still correlates the copies; and on a chromosome, the two would then be in repulsion, lowering
  the variance instead.)
- **An exact result for unlinked copies.** With every copy in the pool, the distribution of copy
  number in a generation depends only on that in the one before (selection of the parents, then
  each copy's gametes), so in an infinite population it can be iterated exactly, with no
  Poisson or weak-selection approximation (`te_theory.py`). It is exact for this model of an
  infinite population (apart from leaving out copy numbers above a limit, `max_copies`), not for a
  finite one, and includes the chance that each copy survives each generation (not mutated or
  silenced: a copy in the pool that dies is dropped). At equilibrium, with $(u - v)/b = 10$, the
  variance is about 9.5 whatever the rates, as above, and the mean is 7.43 at $u = 0.1$, $v = 0.02$,
  $b = 0.008$ ($r = 1.28$), 8.93 at $u = 0.02$, $v = 0.004$, $b = 0.0016$ ($r = 1.06$), and tends to about 9.4,
  not 10, as the rates shrink (the classic formula also leaves out a smaller term, from the skew of
  the distribution).
- **Linkage adds to the variance.** On the focal chromosome, with one crossover per meiosis, a new
  copy stays with its source for longer, so the variance is higher still, and the mean lower. How
  much depends on this recombination regime: the results below shouldn't be taken for chromosomes
  of other genetic lengths, or with other distributions of crossovers.
- **Equilibrium means quasi-stationary.** In a finite population with no copies arriving from
  outside, losing every copy is permanent, so the "equilibrium" of a simulation is a long-lived
  state around which copy number drifts, until it is lost (rarely, at these rates and sizes).

The simulations (`DTWF_TE_mark_sim`, 16 or 20 replicates, each of 200 or 100 diploids) agree with
each of these:

| Check | Simulated | Predicted |
|---|---|---|
| No selection, pool only, $u = 0.1$, $v = 0.02$: $r$ after 5, 10, 20, 30 generations, from 0 | 1.30, 1.37, 1.46, 1.35 (± 0.04 to 0.06) | 1.33, 1.39, 1.395, 1.395 |
| The same with mutation ($\mu = 0.002$) | 1.33, 1.33, 1.35, 1.29 (± 0.04) | 1.30, 1.35, 1.35, 1.35 |
| Equilibrium, pool only, $u = 0.1$, $v = 0.02$, $b = 0.008$ | mean 7.45 ± 0.07, $r$ 1.285 ± 0.005 | 7.43, 1.280 (exact) |
| The same with silencing (each copy surviving with probability 0.98) | mean 5.02 ± 0.08, $r$ 1.284 ± 0.008 | 5.06, 1.296 (exact) |
| The same with half the new copies on the focal chromosome | mean 7.05 ± 0.10, $r$ 1.333 ± 0.010 | lower than 7.43 (linkage) |
| The same with all on the focal chromosome | mean 5.78 ± 0.06, $r$ 1.529 ± 0.015 | lower still |
| Equilibrium, pool only, $u = 0.02$, $v = 0.004$, $b = 0.0016$ | mean 8.7 (generations 275 to 600), $r$ 1.047 ± 0.008 | 8.93, 1.063 (exact) |
| The same on the focal chromosome | mean 8.4 (generations 275 to 600), $r$ 1.087 ± 0.012 | a little lower than 8.93 |

So with nothing linked, the simulator gives the exact result. At the lower rates, the mean
approaches equilibrium over about 300 generations, following the exact curve but about 0.25 copies
below it: in a population of 200 diploids, the mean drifts (selection corrects it at a rate of
only about $u - v$ per generation), and as selection grows with the square of copy number, high
excursions are pulled back harder than low ones, lowering the average a little. Linkage's share
also shrinks with the rates: it raises $r$ by about 0.24 at $u = 0.1$, but by only about 0.04 at
$u = 0.02$, as it mostly acts by keeping new copies with their sources. (A test of the rest of its effect would put
each new copy in either of the parent's genomes, with equal probability, before the crossover: in
coupling or repulsion with its source equally often, so that on average linkage wouldn't keep the
two together, and in the pool the same as the other genome, as above. It would need transposition
to happen before the crossover, so it isn't implemented.) So the classic formula holds
only where rates are small and copies are unlinked, and the simulators, with the pool, can measure
how far each departure moves the equilibrium.

### Recombination

Where crossovers can happen, and at what rates, is discussed in its own note,
{ref}`sec_design_recombination`, as it depends on the details of homology. Its rates are an
annotation found by tracing ({ref}`map nodes <sec_design_recombination_map_nodes>`), and
crossovers are placed by rejection sampling, which suits them better than it suits choosing among
features: every break has a rate, so proposals are rarely rejected, except near strong hotspots.

(sec_design_simulators_resuming)=

## Saving and resuming a simulation

Resuming a simulation is a different requirement from recovering its history:

| Goal | What is needed |
|---|---|
| Resume, with the same biological model | The current genomes, and all the state needed for future events, with the model and its parameters |
| Recover past annotations | Enough of the primary record, for the past genomes kept |
| Resume exactly, or replay | Also the state of the random number generator, the order of operations, the software version, and anything else relevant |

**A GIG saved by a simulator should be enough to resume it.** There is no need to keep the whole
history of every value just to resume, and conversely, keeping the current genomes' values doesn't
make past ones recoverable. The forward microsatellite simulator can
({issue}`410`): `DTWF_microsatellite_sim.run_from_graph()` works out the founders' loci from the
GIG when they aren't given, and so can the simulators of transposable elements, which work out
their caches from the GIG. `from_graph()` makes a simulator with the parameters of its latest
provenance record. This section sets out how a simulator resumes.

### What is saved, and what is worked out again

**Worked out again, not saved:** each current genome's features, e.g. where each microsatellite
is and how many units it has. These are reconstructable annotations (kinds A and B in
{ref}`sec_design_annotations`): they follow from the ancestry, given the annotations on the
anchors. A copy of them in the output would only be a cache of what the GIG already gives: it would
take space in proportion to features × genomes, and could disagree with the graph.

**Saved, as they can't be worked out from the graph:**

- **The annotations on the anchors,** in each anchor's own node metadata, e.g. the
  microsatellites in the coordinates of the default homology root. A repeat ancestor made when
  converting a tree sequence already records which microsatellite it is.
- **The model's parameters, and the random seed,** in a provenance record of each run (below).
- **State held only by the simulator** (kind D in {ref}`sec_design_annotations`), e.g. values
  attached to individuals that have no history. This is the only record of it, so it must be
  saved, e.g. in the metadata of the current genomes' nodes (which simplification keeps, as they
  are samples).
- **Changes that the arrangement of a genome can't show** (recorded changes, kind C in
  {ref}`sec_design_annotations`), e.g. a copy of a transposable element inactivated by a
  mutation, rather than by being broken up (which its arrangement shows, kind B). These must be
  recorded at nodes that simplification keeps, or moved down, as that note discusses: e.g. as
  marks at a single point, which simplification moves down as it does mutations
  ({ref}`above <sec_design_simulators_tes>`).
- **For resuming exactly,** the state of the random number generator. A NumPy generator's state
  is a dict, so it can be saved as JSON.

**Where each goes.** Annotations go on the nodes they describe, not in the top-level metadata
({attr}`~giglib.Tables.metadata`), as simplification renumbers nodes, so node IDs kept there would
go out of date. The parameters of a run go in the provenance table, as in _tskit_ (see
{ref}`sec_usage_provenance`): one record per run (`run`, `run_more`, `run_from_graph`,
`run_from_tree_sequence`), with the simulator's class, the arguments of its constructor (with
defaults), the arguments of the run, and the random seed, drawn and recorded if none is given
(or, for `run_more` without a seed, the state of the generator it continues with), which is also a
record of how the file was made. The simplifications done as a simulation goes add no records:
the constructor's parameters say how often they happen. Provenance holds the only copy of the
parameters: when resuming, `DTWF_simulator.from_graph(gig, **parameters)` reads them from the
latest record of a run of the same class, unless they are given. Each record has a version
(`record_version`), so a record of another version is refused rather than misread, and lists the
parameters that JSON can't hold exactly (e.g. a fitness function, recorded by name), which must be
given. Tests check that a GIG saved to a file resumes with the same parameters and the same cache.
Resuming *exactly* (continuing with the same random numbers as the simulation in memory would)
isn't supported: it would also need the generator's state at the end of the run, and everything
else the simulator holds, in the same order. Recombination rates
are already stored on map nodes, so they need nothing extra.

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

So loading would use the first. For transposable elements, the simulators pass down only from the
family's node of origin, visiting only the nodes that carry its copies ({ref}`above <sec_design_simulators_tes>`).

**A standard approach for every simulator** (partly implemented, {issue}`436`). The simulators
of transposable elements and of microsatellites follow the same pattern: anchors at time +inf, a
cache rebuilt by tracing down from them, and tests that the rebuild equals the cache after
simplification. The shared parts are in {ref}`giglib.tools.annotations <sec_tools_annotations>`:

- **Finding anchors:** each anchor records its features in its node metadata, under a key of the
  simulator's (`"microsatellites"`, `"transposable_elements"`), as a list of intervals of its
  genome, each with anything else the simulator needs (e.g. a locus's unit length, or the element's
  family). {func}`~giglib.tools.annotations.anchored` finds them, so a rebuild needs only the GIG.
- **Tracing features down** to given genomes, with the simulator's rule as a `keep` callback
  ({func}`~giglib.tools.annotations.descent`). Each feature is traced on its own, so the positions
  between features aren't traced, and overlapping features don't mix. Features are followed onto
  any chromosome (e.g. a transposable element that moved between chromosomes); a simulator whose
  record only has positions on chromosome 0 refuses pieces elsewhere in the genomes it rebuilds,
  until it supports several chromosomes ({issue}`421`). What happens on the other chromosomes (all
  their dynamics, or only a source of insertions) is then the simulator's choice.

Each simulator's rules stay in its own rebuild (which copies of an element are competent, how the
units of a locus are counted). Resuming is shared: `DTWF_crossover_sim` checks the founders and
takes the GIG's tables, each simulator's `run_from_graph()` then rebuilds its own cache, and
`from_graph()` reads the parameters from provenance ({issue}`435`). Still to share: laying out
founders' iedges to anchors, and a test helper that compares the cache with the rebuild.

Other features could later be anchored in the same way, e.g. a centromere in the TE simulators,
recorded as the microsatellite simulator records its own (an anchored feature with
`"centromere": True`).

## Lessons from SLiM

[SLiM](https://github.com/MesserLab/SLiM), the forward simulator that records tree sequences, has
solved many of the practical problems of a simulator at scale, and several of its solutions carry
over (others, about annotations themselves, are in {ref}`sec_design_annotations`):

- **Unchanged blocks are shared, not copied.** SLiM divides each genome into blocks (*mutation
  runs*), and a child that inherits a block unchanged shares it with its parent, rather than copying
  it. Once shared, a block is never modified: a change makes a new block. SLiM even times different
  numbers of blocks during a simulation, and uses the fastest. This is the sharing of blocks proposed
  above ({ref}`sec_design_simulators_memory`), and shows it works. So the helpers should treat a
  genome's annotation arrays as immutable once made, so that sharing can be added later without
  changing how they are used.
- **Choosing where a mutation goes is fast.** SLiM places mutations only in its genomic elements,
  at their rates. It makes a lookup table (an *alias table*) over these intervals, weighted by rate
  times length, once, then chooses an interval for each mutation in constant time, and a position
  in it uniformly. This answers the question of choosing among all features (above), and is
  probably better than rejection sampling where eligible features are sparse; the table must be
  rebuilt (or updated) when the features change, so would be made once per genome, not per
  mutation.
- **A saved simulation can be resumed.** SLiM writes the simulation's state into a tree sequence's
  metadata: the model, the time and the file version in the top-level metadata, under a `"SLiM"`
  key (so that other programs' metadata can coexist, with the user's own under `"user_metadata"`);
  each mutation's type, origin and effects in its row of the mutation table; and each individual's
  pedigree, age, sex and the user's *tags* (values the user attaches to it) in its row of the
  individual table. So state held by the simulator (kind D) is saved in the metadata of the
  current individuals, as proposed above. One gap: the parameters of a mutation type aren't saved,
  so a script that resumes must define them again.
- **What every genome has is stored once.** When a mutation is fixed, SLiM removes it from every
  genome and stores it once, as a *substitution*. An annotation that every current genome has could
  be stored once in the same way, which may save much of the memory of annotations that are mostly
  fixed.

(sec_design_simulators_tests)=

## Tests and benchmarks

The helpers are worth having only if they are tested, as a simulation that resumes with wrong
features is silently wrong:

- **A round trip:** simulate, save to a file, load, work out the features again, and compare them
  with the simulator's own record for every current genome. They must be identical.
- **Resuming:** continuing from the loaded file gives the same result as continuing the
  simulation in memory, with the same random number generator.
- **After simplification,** both restricted and full, as these remove nodes between the
  anchors and the current genomes.
- **Sampling** in proportion to rates, against known distributions, including rates per locus and
  per position.
- **Peak memory and time per birth,** measured separately for passing annotations down, placing
  mutations, placing crossovers, look-ups and simplification, varying genome length, density of
  features, rates of events, depth of ancestry and fragmentation, compared with the existing `Loci`
  simulator: replacing it should have a clear benefit, and no unexplained slowdown.
- **The two simulators of transposable elements against each other**
  ({ref}`above <sec_design_simulators_tes>`), as dead copies accumulate: time and memory per birth,
  and for the rebuild. Both should grow with the competent copies in the second, and with all the
  element's material in the first, which also works out which copies are competent at each birth
  rather than keeping them. The measurements say how far the first can be run, and go in the
  findings table of `evaluation/README.md`.

The first three are the tests that {ref}`sec_design_performance` asks of any cache: a record kept
between calls gives the same results as working it out again.

## Open questions

- **The anchors must survive simplification.** The default homology root is a root, so it is always kept.
  Founders from a tree sequence are removed by full simplification, so the anchors would be the
  repeat ancestors (also roots), or nodes that simplification is told to keep ({issue}`244`).
- **Duplicated features.** A pass from the oldest nodes finds every copy, but stabbing finds one.
  A record for each genome must say how copies are counted: `Loci` assumes one of each locus.
- **How to version a simulator's provenance record** ({issue}`435`), so that a file saved by an
  older simulator is recognised, as SLiM does with its file version, under its `"SLiM"` key.
- **When does rejection sampling stop being competitive,** as the density of features and the rate
  of mutation increase? Is sharing blocks of annotations between genomes worth its extra complexity?

## Steps

1. The helper for carrying an annotation through iedges (step 1 of
   {ref}`sec_design_annotations`), used by the simulator as it runs in place of `_child_loci()`,
   and one that works out the features of given genomes by passing them down from the oldest
   nodes.
2. ~~The microsatellite simulator saves the annotations on its anchors, and `run_from_graph()`
   works out the founders' loci when they aren't given.~~ Done ({issue}`410`). The annotations are
   in the anchors' own node metadata, not the top-level metadata, as simplification renumbers
   nodes, so node IDs kept in the top-level metadata would go out of date. Its parameters aren't
   saved yet: they will go in a provenance record of each run ({issue}`435`).
3. The tests above.
4. Replace `Loci` with annotations once they are shown to be as fast and as compact, measured with
   `evaluation/performance.py`.
5. Later, transposable elements with an index of active copies, once there is a simulator of them.
