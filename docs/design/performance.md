(sec_design_performance)=

# Performance

**Status: Implemented** (the rules, and where they are applied), **and Proposed** (what remains).
Related: {issue}`86` (speeding up forward simulations), {issue}`294` (realistic, chromosome-scale
simulations), {issue}`140` (the homology index), {issue}`102` (placing crossovers by sampling),
{issue}`138` (a compiled core).

## Summary

- Costs are judged against the **target scale**: forward simulations of tens to hundreds of
  thousands of individuals, with chromosomes of tens of megabases, so a few microseconds per
  meiosis (see {ref}`sec_design_storage_target`).
- So the time of each operation should grow at most **linearly in what it is about** (e.g. the
  rows added, the intervals traced, the genome), and not with the size of the whole graph, or of
  everything traced so far. Most of the speed-ups so far have removed a hidden quadratic step, in
  which something that grows was scanned or rebuilt for each of many small changes.
- The remaining costs are of a different kind: finding homology to place crossovers grows with the
  depth of the graph and the length of the genome, which sampling and stabbing address,
  and the constant costs of Python, which a compiled core would address.
- Every change is measured with the
  [evaluation scripts](https://github.com/hyanwong/giglib/tree/main/evaluation), and the findings
  that justified it are recorded in the table of findings of their
  [README](https://github.com/hyanwong/giglib/blob/main/evaluation/README.md), with the pull
  request that acted on them. This note explains the rules and points to the code; the numbers are
  in that table.

## What costs grow with

A forward simulation adds a generation of genomes at a time, and for each meiosis finds the
homology between the two parents, to place crossovers; it simplifies from time to time. So the
costs that matter are per meiosis, and they can grow with:

1. **The population size,** if an operation touches every genome, or every lineage meeting at a
   common ancestor. The case `scaling_population` measures this.
2. **The depth of the graph,** if an operation traces lineages back through many generations: until
   simplification stops the graph deepening, at about the time to the most recent common ancestor.
   The case `scaling_depth` measures this.
3. **The length of the genome,** as a longer genome has more recombination breakpoints (so more
   iedges per node, and more intervals to trace), and more microsatellites and other structural
   variants. The case `genome_length` measures this.

An operation that is linear in each of these can still be too slow (see "What remains", below),
but an operation that grows as the product of two of them, or as the square of one, soon dominates:
e.g. converting a 50 Mb chromosome from msprime would have taken about 19 minutes, rather than 17 s.

## Rules

**Don't scan what grows to change or query a small part of it.** A set of intervals is a sorted list
of `(left, right)` tuples (see {mod}`giglib.intervals`), so the intervals overlapping a range can be
found by bisection ({func}`~giglib.intervals.overlapping`), and an interval added in place by bisection
({func}`~giglib.intervals.add`), rather than by scanning or sorting the whole set again ({func}`~giglib.intervals.union`).
Operations on two sets ({func}`~giglib.intervals.subtract`, {func}`~giglib.intervals.intersect`) take time proportional to the
two sets, but `subtract` skips the parts of the second set that are before each interval of the
first by bisection, so that subtracting a large set from a small one doesn't scan it.

**Count, rather than cut into pieces.** Where many sets of intervals meet (e.g. the lineages of many
genomes at a common ancestor), cutting the positions into pieces covered by the same sets, and
visiting each set in each piece, takes time proportional to pieces × sets. If only the positions
covered more than once are needed, a single sweep that counts the sets covering each position
({func}`~giglib.intervals.covered_more_than_once`) takes time proportional to the number of intervals.

**Record the common case once, and only the differences.** If most elements share a value, store
it once, and for each element only where it differs: e.g. when converting a tree sequence with
indels, the gaps of the ancestral states are recorded once, and each node's offset from them only
where a mutation changes it. Where the differences are themselves common (microsatellites differ
between most genomes), record them relative to a parent, and pass them down lazily: a mutation's
change is added once at its node, for the whole subtree below it, rather than to every node below
it, so the conversion takes time proportional to the edges times the depth of the trees, plus the
mutations and the lengths of their alleles, rather than to the sites times the nodes ({pr}`344`).

**Stop as soon as the answer is known, and check lazily.** A search that only needs the most recent
homology can stop once every position still being traced has found some, and the check for that
should stop at the first position that hasn't, rather than first listing everything left to check.

**Index what is looked up repeatedly,** and keep the index up to date as rows are added, rather than
building it for each lookup: e.g. the rows of the iedges for each child, the blocks of homology by
position, and (deferred) the homology index.

**Do incremental work incrementally, but only where it is provably valid.** Validation only checks
the rows added since it was last run (see {ref}`sec_validation_incremental`), as a simulation
validates once per generation, and a walk along a chain of homology reuses the parts of the
lineages traced for the last block. Reusing earlier work, or caching it, is a common source of
subtle errors, so:

- reuse earlier work only where the data show it is still valid (e.g. the steps of a lineage whose
  span contains the new position, or the rows already validated), not on a heuristic;
- give exactly the same results as recomputing, and test that directly, comparing the incremental
  and non-incremental versions, both in the order that reuses most and in random orders;
- tie anything kept between calls to the version of the tables it was computed from, using the
  records kept for validity (the iedge table's serial number, which changes when the table is
  replaced, and the node table's version, which changes when existing nodes change), and discard
  it when existing rows change, rather than relying on callers to. Rows added since needn't
  discard it, if the rule for reusing it covers them: e.g. in valid tables, a new iedge can only
  add a parent where a lineage ended, and tracing continues from the last step reused, so a cache
  of lineages stays valid as a simulation adds rows;
- don't let reuse skip the checks that recomputing would make (e.g. that the rows used have been
  validated): repeat them for the reused part (if only when something may have changed, such as
  when there are rows that haven't been validated), or make sure they can't have changed;
- keep its scope explicit and short (e.g. a cache passed in by the caller, one per crossover), so
  that it can't outlive the tables it describes;
- measure the gain, and record what still grows with the size of the data.

## Where they are applied

| Where | What | Rule | PR |
|---|---|---|---|
| Tables | Columns in preallocated arrays that grow by doubling; indexes kept up to date as rows are added (see {ref}`sec_design_storage`) | Index | |
| `Tables.validate()` | Only the rows added since the last call | Incremental | {pr}`190` |
| `Tables.find_homology_block()` | The steps of the last lineage that are still valid reused along a walk, from a cache tied to the tables' version | Incremental | {pr}`332` |
| {mod}`giglib.intervals` | Sorted lists of tuples, rather than a general interval library | | {pr}`234` |
| `Tables.find_homology()` | In `closest_homologues` mode, stop once every position being traced has found homology | Stop | {pr}`230` |
| `Tables.find_homology()` | Positions found so far updated by bisection ({func}`~giglib.intervals.add`, {func}`~giglib.intervals.subtract`), and the check for stopping made lazy | Don't scan, Stop | {pr}`297` |
| `Tables.simplify()` | Branch points found by counting; each lineage compared only with the branch points in its span | Count, Don't scan | {pr}`273` |
| `Tables.simplify()` | Material passed up only through the iedges it overlaps | Don't scan | {pr}`299` |
| `Tables.sample_resolve()` | Material passed up only through the iedges it overlaps (now `trim_to_ancestry()`, which is `simplify(iedges_only=True)`) | Don't scan | {pr}`301` |
| `giglib.tools.homology` | Blocks found through an index; links between blocks found once, comparing only blocks within `max_gap` | Index, Don't scan | {pr}`269` |
| `giglib.tools.recombination` | Crossovers placed using the longest path through each block, in one pass along the links in each direction, rather than a dynamic programming repeated for each greedy chain | Don't scan | {pr}`310` |
| `giglib.tools.recombination` | Crossovers placed by stabbing proposed breaks, searching for the homology near each from a guess, rather than finding all the homology | Stop, Don't scan | {pr}`314` |
| Forward microsatellite simulator | Each genome's loci as arrays, a child's as two slices of its parents', and only the loci that change visited; the loci handed over from msprime founders or between simulations as arrays too (`Loci`), with the unit lengths once | Differences, Count | {pr}`319`, {pr}`345` |
| `giglib.tools.recombination` | Each block compared only with the excluded regions that overlap it | Don't scan | {pr}`291` |
| `giglib.tools.recombination` | While walking a chain, a stretch of `u` with no homology skipped in one stab, using the range of positions over which `Tables.find_homology_block()` would make the same choices | Don't scan | {pr}`430` |
| `giglib.tools.indels` | Each node's gaps recorded as differences from the ancestral gaps | Differences | {pr}`295` |

## What remains

At 50 Mb (case `genome_length`), every step is linear in the length of the genome, and placing
crossovers by stabbing proposed breaks ({func}`~giglib.tools.recombination.sample_crossover`,
{ref}`sec_design_recombination_stabbing`) makes a generation take about half a second rather than tens
of seconds, as it no longer finds the homology of the whole genome. What remains is mostly
bookkeeping that grows with the number of loci, and in a large population, the cost of tracing,
which grows with the depth of the graph (see {ref}`sec_design_storage_target`). In order:

1. **Keep finding homology from growing with depth:** stabbing traces single lineages, which
   lengthen with every generation that isn't simplified, so simplifying often keeps them short. The
   homology index ({ref}`sec_design_homology_index`, {issue}`140`), which would make finding
   homology a lookup, is deferred while this is enough.
2. **A compiled core** ({ref}`sec_design_storage_core`, {issue}`138`), for the constant costs of
   Python: tens of microseconds per meiosis, mostly adding rows and simplifying.
3. **Meioses in parallel.** Within a generation of a Wright–Fisher simulation, each child's
   crossovers depend only on its parents' ancestry, recorded in earlier generations, so the
   searches could run in parallel on many cores (e.g. 192, for large simulations), with a generation
   in two phases: find every child's crossovers (and other events), reading but not changing the
   tables, then add all the new rows. This needs searches that change no shared state (no index or
   cache built lazily during a search), and a random number generator for each child (e.g. spawned
   from the run's seed), so that the results don't depend on the number of workers. The simulators
   already build a generation in these two phases (`plan_inheritance()` and `add_inheritance()`
   of `DTWF_simulator`, {pr}`409`), but serially, and with one generator for the run, passed to
   each plan, as making a generator for each child costs about 10 µs in Python. In Python, the
   global interpreter lock stops threads from helping, and processes need the tables shared
   between them, so this is best done with the compiled core, whose threads could share the
   tables. The gain is at most the number of cores, less the serial parts (adding rows,
   simplifying), so it multiplies the gain from compiling, rather than replacing it. To keep
   adding rows cheap, the core could add a generation's planned iedges in one call (an
   `add_rows()` method, with the same checks as `add_row()`), rather than one row at a time.

## Practice

- **Measure before and after** each change, with `evaluation/performance.py` and
  `evaluation/compare.py`, one case at a time on an otherwise idle machine, and check that results
  are identical (e.g. by saving the output of the old code and comparing). Differences of a few
  percent are within the noise of a laptop. Check that stages the change doesn't touch are
  unchanged (a busy machine can slow a whole run by 20% or more), and interleave the runs of the
  versions compared (see the evaluation README).
- **Measure the case a change is for before building on it:** an optimisation aimed at a path
  that the cases don't exercise yet (or that a better approach may replace) can't be judged, and
  may turn out to give nothing.
- **Look for growth, not just speed:** time each operation at several sizes (e.g. 1, 5 and 50 Mb),
  and profile where the time grows faster than the size.
- **Record the findings** in the evaluation README, linked to the pull request.
- **Keep the code clear:** optimise the algorithm's complexity on critical paths, and leave
  micro-optimisation until measurements show it is needed.
