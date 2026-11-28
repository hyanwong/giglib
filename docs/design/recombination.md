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

**Status: Proposed** ({issue}`102`). How to place a crossover by the rules above without finding
all the homology between the two genomes, which takes most of the time of the simulators that
place crossovers by homology (see the comparison with _tskit_ in the
[evaluation findings](https://github.com/hyanwong/giglib/blob/main/evaluation/README.md)).
Experiments are needed to decide whether it works (listed at the end).

**The current method.** {func}`~giglib.tools.recombination.allowed_crossovers` finds the homology
between the whole of `u` and the whole of `v`, joins it into chains, and lists every allowed
*crossover*: a pair `(b, d)` of a break `b` of `u` (between its positions `b - 1` and `b`) and an
offset `d`, such that both positions are in a block of a chain at least `L` long, in the same
orientation, with map `x → x + d`. The break in `v` is then at `b + d`.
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
2. **Chains** are found greedily ({func}`~giglib.tools.homology.chains`): first the one with the
   most homology, and so on, each block belonging to exactly one chain. Which chain a block is in
   depends on blocks anywhere in the genomes.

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
position don't depend on the window, widening only needs to trace the *new* positions of `u`,
although `v`'s lineages may be traced again each time. To show that a path is at least `L`
long, the window only needs to cover `L` of its positions in blocks, plus its gaps, each at most
`g`, so the window needed is bounded, and is usually about `L` when gaps are few.

### Choosing the crossover

1. Choose a break `b` of `u` uniformly.
2. Find the offsets `D(b)` for which `(b, d)` is allowed, as above.
3. If `D(b)` is empty, choose again (from step 1). Otherwise choose `d` from `D(b)`, and cross over
   between `b` in `u` and `b + d` in `v`.

**The distribution.** The chance of each crossover `(b, d)` is then proportional to `1 / |D(b)|`,
where the current method gives every allowed crossover the same chance. The two agree wherever a
break has at most one allowed offset, i.e. except where `u`'s region is in more than one long
chain in `v`, as in copy-number variants and long segmental duplications. To match exactly,
accept `b` with probability `|D(b)| / M`, for a bound `M` on `|D(b)|`, and then choose `d`
uniformly. Which of these is more realistic is a policy question. Choosing `b` in `u` makes the method
asymmetric, so a simulator may want to choose which parent's genome plays the part of `u` at
random.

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

The fall-back can't be the current {func}`~giglib.tools.recombination.allowed_crossovers`, as its
greedy chains allow fewer crossovers than the rule above: a block that a long path passes through
may have been put in a short chain by the greedy choice. Applying the rule to the whole genomes
means finding, for each block, the longest path through it: the longest path ending at it, plus
the longest that continues after it. Each can be found in one pass along the links (forwards and
backwards in `u`), as the links never go backwards in `u`.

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

**Gene conversion** needs a different rule, not just a weaker one: it can use any block, without
a chain, but between TE copies it also needs homology that is *not* the closest. A position in a TE
that `u` and `v` share has its allelic copy as its closest homologue, so the closest homologues never
pair it with the other copies of the TE. Gene conversion between TE copies (non-allelic gene
conversion) therefore needs the remote homology of a tract (mode `"all"`, with `time_cutoff` to limit
the work), or the TE copies within `u` itself (`u == v`). The same sampling applies to it (choose a
tract, then find its homology) but without the chain test, and with its own rate, so both kinds of
event share the mechanism but not the rules ({issue}`186`).

### What it needs from giglib

- {meth}`~giglib.Tables.find_homology` finding the closest homologues in `v` of an interval of `u`
  only, stopping once each of its positions has found them (or reached a root, or `time_cutoff`).
  This is the interval version of "the homologous positions of a single position" in the
  {ref}`homology design note <sec_design_homology>`.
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
   genome length and depth grow, in the microsatellite and single-origin simulations.
5. **Ectopic crossovers:** how often crossovers join paralogous rather than allelic positions,
   against `L`. Neither method can tell a long segmental duplication from allelic homology (both
   are long chains), so this is a question about `L`, not about sampling. It needs a way to label
   a pair of positions as allelic or paralogous in a simulation (e.g. from whether their MRCA is
   where their lineages split, or where a region was copied).

**Open questions:** whether to weight crossovers by `1 / |D(b)|` or uniformly (above); whether,
where a break is in several long chains, the longest should be preferred (which would need the
window widened until the competing paths are resolved); and good values of `T`.

(sec_design_recombination_annotations)=

## Annotations inherited from ancestors (e.g. centromeres)

Some rules apply to *regions*: e.g. crossovers are suppressed within a centromere, but gene
conversion is allowed there ({issue}`186`). Without a reference, a simulator needs a way to know
whether a position of a genome is in such a region, even after many generations of insertions,
deletions and copying have changed its coordinates.

The answer is to define the region on **ancestors**, and let descendants inherit it through
homology, as they inherit alleles. In a simulation, the natural ancestors are the founder genomes
(the roots): e.g. a position is *centromeric* if it traces back to a centromeric position in a
root. This stays reference-free: the annotation is attached to genomes in the graph, not to an
external reference, and different founders could even have different annotations. It also answers
the question in {issue}`186` of whether suppression of recombination is inherited: it is. This is
a modelling assumption, suited to features that follow the sequence: a simulator could also
suppress recombination using masks or rates that depend on the current genotype or context
(e.g. sex, or a centromere that moves).

- **Copied material** inherits the annotation of its source (e.g. a new copy of a centromeric repeat
  unit is centromeric).
- **New material** (inserted positions with no parent, see {ref}`sec_design_insertions`) has no
  ancestor to inherit from, so gets a default, or an annotation given by the simulator when it
  creates the insertion.
- **Finding the annotation** of a position means tracing it up to a root, which is the same
  tracing as for finding homology, so the same caches (e.g. the homology table) make it fast.
- **Annotations could also be rates** rather than yes or no, e.g. a recombination rate map defined on
  the founders, and carried by every genome descended from them, however rearranged.

An annotation like this is a *policy* input, given by the simulator. Tracing a position to its
ancestors, and looking up what is there, is *mechanism*, which _giglib_ could provide.

## Some cases

| Case | Homology between `u` and `v` | Effect |
|---|---|---|
| Microsatellites, centromeric repeats that change length | Many small shifts | Allelic chains stay long; crossovers are unaffected |
| TE copies at different places | Short blocks, far off the diagonal | No crossovers between copies; gene conversion allowed |
| Large segmental duplications | Long paralogous blocks | Non-allelic crossovers possible, if `L` allows them (e.g. at a lower rate) |
| Copy-number variants (e.g. tandem copies) | A grid of parallel blocks; the allelic pairing of copies is ambiguous | Allelic crossovers through one pairing; unequal crossovers (other pairings) change copy number |
| Heterozygous inversion | A reversed block | Breaks the chain; crossovers within it are excluded by requiring the same orientation as the allelic chain |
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
