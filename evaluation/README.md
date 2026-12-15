# Evaluation

Scripts to evaluate giglib **by hand**, modelled on
[tsdate's](https://github.com/tskit-dev/tsdate/tree/main/evaluation). They are not part of the
package or of the unit tests (pytest only collects `tests/`), and may need extra dependencies:
`pip install -r evaluation/requirements.txt`. They run giglib from this checkout.

Results go to `evaluation/results/`, which is git-ignored except for `performance.csv`, which
is committed as a reference to check progress against. Each row records the giglib version, git
SHA (suffixed `-dirty` if tracked files have uncommitted changes), CPU, OS, Python version and
timestamp.

| Script | Purpose |
|---|---|
| `performance.py` | Times core operations, in named cases (`--cases`). Writes one row per case, size and repeat. |
| `compare.py` | Compares two `performance.py` CSVs case by case (see below). |
| `compare_versions.py` | Runs cases on several commits, in interleaved rounds, and compares each with the one before (see below). |
| `two_point.py` | The accuracy and speed of searching for homology from a guess (`Tables.find_homology_block`, see the "Finding homology quickly" design note), in msprime genomes converted to GIGs, whose alignment coordinates give the true homology of every position: how often the block found is correct, from guesses near and far, and how fast. |
| `chain_length.py` | The cost of `min_chain_length` when placing crossovers by sampling (`recombination.sample_crossover`), in msprime genomes converted to GIGs: the time, stabs and proposals per crossover, fall-backs, and whether the blocks walked end at shifts or at recombination breakpoints. |
| `horizon_schedule.py` | How often to simplify fully, in a forward simulation from msprime founders: the cost of simplifying with a horizon at the founders as the simulation goes on, and the cost of a full simplification and how much of the founders' ancestry it would remove. |
| `simplify_intervals.py` | The total time of a forward simulation from msprime founders with different schedules of restricted and full simplification (the simulators' `simplify_interval` and `full_simplify_interval`). |
| `simplify_changes.py` | How much of a fully simplified graph changes when it is simplified again later (to estimate what incremental simplification would save): iedges unchanged, removed or changed, and new, by original node IDs, with how far above the last samples the changes are. |
| `extrapolate.py` | Extrapolates the cost per meiosis of a forward simulation to a large population, from the cases `scaling_population` and `scaling_depth` (see below). |

```
python evaluation/performance.py
python evaluation/performance.py --quick   # a fast smoke test, written to performance_quick.csv
python evaluation/performance.py --large   # also the extra, slow sizes of some cases
python evaluation/performance.py --memory  # also the peak memory of each row (slow: timings not comparable)
python evaluation/extrapolate.py evaluation/results/performance.csv --population 100000
```

## Memory

Memory is checked as a secondary, lightweight measure: not optimised, but checked so that, for
example, an index doesn't multiply the memory needed by orders of magnitude. With `--memory`,
each row also has a `peak_memory_mb` column: the peak memory traced by Python's `tracemalloc`
(which includes numpy arrays) while that row was computed, including what the case already held
(e.g. the simulated graph). Tracing memory slows Python down several times, so a memory run's
times aren't comparable with other runs: it runs each case once, and writes to
`performance_memory.csv` by default. To compare the memory of two approaches, run their cases in
the same memory run.

## Comparing performance across commits

To test whether a change affects speed, run the same cases on each version and compare:

```
git checkout main
python evaluation/performance.py --repeats 3 --output base.csv
git checkout my-branch
python evaluation/performance.py --repeats 3 --output new.csv
python evaluation/compare.py evaluation/results/base.csv evaluation/results/new.csv
```

If the base commit predates these scripts, run them from a separate worktree of that commit
instead, with this `evaluation/` folder copied in. The scripts run the giglib in the folder above
them, so this measures the base commit's code, and the copy is untracked, so the git SHA is not
marked `-dirty`:

```
git worktree add ../giglib-base <base-commit>
cp -r evaluation ../giglib-base/
python ../giglib-base/evaluation/performance.py --repeats 3 --output base.csv
python evaluation/performance.py --repeats 3 --output new.csv
python evaluation/compare.py ../giglib-base/evaluation/results/base.csv evaluation/results/new.csv
git worktree remove --force ../giglib-base
```

To compare several commits at once, `compare_versions.py` does all this: it makes a worktree of
each commit (reused if it exists), copies this `evaluation/` folder into it as an untracked folder
(so that runs aren't marked `-dirty`, even where the commit has an older `evaluation/` of its own),
runs the cases on each commit in turn, alternating the order over the rounds, and compares each
commit with the one before. Prevent the computer from sleeping during long runs (on macOS, with
`caffeinate -i`):

```
caffeinate -i python evaluation/compare_versions.py <commit> <commit> ... --cases genome_length population_size --rounds 2 --large
```

Cases that use features the base commit lacks will fail there: use `--cases` to choose those
that run on both.

For each case it prints the median value in each run, and the ratio new/base (below 1 is
better). Differences smaller than the min-to-max spread of the repeats are shown as `~` (noise),
so use at least 3 repeats and keep the machine otherwise idle. `compare.py` also prints the CPU
of each run: if they differ, the ratios include hardware effects.

**How much to run.** A full run takes a long time (`genome_length` at 50 Mb takes several
minutes, most of it placing crossovers, which should get faster), so measure in tiers:

- **While developing:** only the case the change is for, at sizes far enough apart to show
  growth but cheap to run (e.g. `--cases genome_length --sizes 1000 10000`), interleaved for a
  few rounds (see below): a few minutes.
- **For a pull request's findings row:** the cases that use the changed code, at their own sizes,
  and the largest sizes (`--large`, e.g. 50 Mb for `genome_length`) once each, interleaved. The
  full evaluation is at chromosome scale: smaller sizes are only for developing.
- **Not** the cases that the change doesn't touch, except as a control.

A laptop that isn't idle (e.g. a browser or an editor using the CPU) can make whole runs 20% to
2 times slower, e.g. if the system moves a long job to slower cores, which repeats within a run
don't reveal. Two habits guard against this:

- **Check a control:** cases or stages that the change doesn't touch (e.g. the `msprime` and
  `conversion` stages of `genome_length`, or the `tskit` variants) should come out at about 1.0.
  If they don't, the conditions differed, and the comparison is invalid.
- **Interleave the runs** of the versions being compared, rather than running one after the
  other, so that changes in conditions affect them alike: e.g. from a worktree of each version,
  run `--repeats 1` in turn, for several rounds, and join each version's rounds into one file
  before comparing. Change the order in each round, so that no version always runs last (when
  conditions may have drifted, e.g. as the machine warms up):

  ```
  for round in 1 2 3; do
    order=("../giglib-base" "."); (( round % 2 == 0 )) && order=("." "../giglib-base")
    for dir in "${order[@]}"; do
      (cd $dir && python evaluation/performance.py --cases genome_length --repeats 1 --output r$round.csv)
    done
  done
  for dir in ../giglib-base .; do
    (cd $dir/evaluation/results && head -1 r1.csv > rounds.csv && tail -q -n +2 r?.csv >> rounds.csv)
  done
  python evaluation/compare.py ../giglib-base/evaluation/results/rounds.csv evaluation/results/rounds.csv
  ```

To compare with the committed reference, write the new results to a *different* file (so as not
to overwrite it), and compare with `evaluation/results/performance.csv`. To compare with an
older commit's reference, use `git show <commit>:evaluation/results/performance.csv > old.csv`.
To update the reference, re-run without `--output`, and commit `performance.csv`.

## Adding a case

Add a function to `performance.py` that takes a size and yields rows (dicts with `variant`,
`size` and `value`), and add it to `CASES` with its unit and the sizes to use (normally, and
with `--quick`). Time with `common.best_time()`, which warms up first, then takes the best of
several timings.

Cases with genomes of chromosome scale use the same realistic settings: microsatellites every
2 kb and small indels (at 10^-9 per position per generation) on founders with an
msprime-generated history (Ne = 10^4), and crossovers placed by sampling, with chains of homology
of at least `CHAIN` (20 kb, long enough to avoid ectopic crossovers between LTR elements). Where a
case measures something that older code did differently, it can detect what the code supports
and do the equivalent (as `population_size` simplifies fully every 10 generations where
restricted simplification isn't available), so that `compare_versions.py` can show the history
of a change under the same settings.

## Findings

Measurements that justified changes, with the PR in which they were made (times on an Apple M2):

| Finding | PR |
|---|---|
| Mapping positions with `PositionMap` makes decoding haplotypes about 10% slower (a small object per iedge traced), accepted for correctness | #189 |
| Adding an iedge takes about 1.5 µs without validation. Validating incrementally costs about 0.5 µs per iedge if done once at the end, but each call to `validate()` has a fixed cost of about 50 µs, so validating after every row costs about 60 µs per iedge. Simulations therefore validate once per generation, using the validated rows | #190 |
| `find_homology(mode="closest_homologues")` traced every lineage to the roots. In a graph where every position descends from a single base (20 genomes, 400 generations, genomes of length 46 and 84), that took 90 s, against 0.1 s for `"first_mrca"`. Stopping once every position still being traced has found homology gives the same results in 2.5 s | #230 |
| Most of the time of `find_homology` and `sample_resolve` went into the general-purpose `portion` interval library (3.7 µs per intersection of two intervals, against 0.23 µs for plain `(left, right)` tuples). With giglib's own operations on sorted lists of intervals (and a single sweep to cut a node's genome into pieces with the same copies), the same results take 3.5 to 50 times less time for `find_homology` (e.g. 0.40 s to 0.02 s for `"closest_homologues"` between genomes of a forward simulation with microsatellites, over 80 generations), and about 3 times less for `sample_resolve` | #234 |
| Simplifying before finding homology (cases `simplify_microsatellites` and `simplify_single_origin`, against `homology_microsatellites` and `homology_single_origin`) gives the same homology records, and the gain grows with the depth of the graph. For microsatellites over 20 to 80 generations, simplifying (15 to 35 ms) removes 75% to 93% of the nodes, and makes `find_homology` 2.5 to 9 times faster per pair (e.g. 20.7 to 2.2 ms for `"all"` after 80 generations). For genomes grown from a single base over 400 generations, it removes 99% of the nodes in 17 ms, and `"all"` takes 53 ms per pair rather than 1.55 s. So simplifying pays for itself after a few pairs. Rebuilding `intervals.pieces` on `coverage` (#241), to share one sweep with `simplify`, costs at most about 5% in `find_homology` | #247 |
| Compared with tskit on a simulation without structural variants (case `tskit_comparison`: populations of 20 to 100 haploid genomes of 10 kb, 100 generations, a crossover in half the children, simplifying every 10 generations), giglib with crossovers at coordinates takes about 6 times as long per generation (4.2 against 0.68 ms for 100 genomes), almost all of it in `simplify()`, which is 60 to 85 times slower than tskit's (adding rows takes about twice as long). Checking each crossover against the parents' homology, as the simulators with structural variants must, takes 65 to 155 times as long as tskit (106 ms per generation for 100 genomes), over 90% of it finding homology, which grows faster than the population size (0.8 to 2 ms per crossover). So finding homology is what to speed up first (e.g. #102, #140), before compiling the core | #257 |
| A centromere makes chaining, not finding homology, the bottleneck (case `microsatellites_centromere`: 10 diploids, genomes of 10 kb, 20 generations, a centromere of 0 to 40 units of 10 positions, all homologous to each other). The homology between two parents' centromeres is a grid of a record for each pair of units, so records grow as the square of the number of units (16 to 581 per pair). The simulation per generation goes from 22 ms with no centromere to 866 ms with 40 units, but `find_homology` per pair only from 2.7 to 6.2 ms: in a profile with 40 units, `allowed_crossovers` spends 46% of its time in `homology_blocks` (of which `find_homology` is 15%, and most of the rest is rebuilding each block's map on every access), and 54% in `chains` (comparing pairs of blocks, so quadratic in their number). So the homology tools need near-linear chaining (only comparing blocks within `max_gap`, as the homology design note suggests), and blocks that store their map, before tandem arrays scale | #267 |
| `simplify()` cut each node's genome into pieces covered by the same segments, and added an iedge for every segment in every piece where two or more met, merging them afterwards: where many lineages meet (e.g. at the founders' common ancestor), that grew as pieces × lineages (about 2 million iedges added to output 47,000, for 3,000 genomes). Finding where segments meet by counting them, and adding each segment's iedges there already merged, gives identical results, and the cost of simplifying per meiosis (case `scaling_population`, #272) no longer grows with the population size: 19 to 21 µs for 100 to 3,000 genomes, against 26 to 158 µs before. Existing cases are unchanged or 5% to 15% faster | #273 |
| How the cost per meiosis grows (cases `scaling_population` and `scaling_depth`, on the simulation of `tskit_comparison`, extrapolated with `extrapolate.py`), with `simplify()` as fixed in #273: tskit's is about 7 µs whatever the size. In giglib, adding rows takes 3.5 to 7 µs and simplifying about 20 µs, both whatever the population size (simplifying grows slowly with depth, to about 38 µs at 540 generations deep); checking crossovers against homology is flat in the population size (about 300 µs) but grows with the depth of the graph (265 µs at 20 generations deep, 1,220 µs at 180). Extrapolated to 100,000 genomes at equilibrium (about 2N generations deep), finding homology would take of the order of 0.1 s per meiosis, against a budget of a few µs (see "Target scale" in the storage design note), and everything else about 200 µs. So finding homology must stop growing with depth (the homology index), and then the constant costs need a compiled core | #272 |
| In `giglib.tools.homology`, finding the block that a piece of homology continues through an index (rather than scanning all the blocks, building a map for each), and finding the links between blocks once (comparing only blocks within `max_gap`), rather than comparing every pair again for each chain that `chains` takes, give the same blocks and chains. In a simulation with a centromere of 40 units, each meiosis had about 50 blocks, which made 49 chains, so the dynamic programming was repeated 49 times over about 650 pairs of blocks, of which 9 could link. The simulation per generation is now 2 times faster with 20 units (143 to 73 ms) and 3.7 times faster with 40 (883 to 241 ms), and unchanged without a centromere. `find_homology` is again most of the time (about 63%, against 19% for `chains`), which sampling (#102) and the homology index (#140) address | #269 |
| How costs grow with the genome length (case `genome_length`: 10 diploid founders simulated backward with msprime, a microsatellite every 2 kb, continued forward for 2 generations with `run_from`), from 1 to 5 to 50 Mb: converting the founders to a GIG takes 0.3, 1.5 and 17 s, and the forward simulation 0.8, 4.6 and 51 s per generation, both linear (the conversion was quadratic, 11.4 s at 5 Mb and an estimated 19 minutes at 50 Mb, before #295, and `allowed_crossovers` grew as blocks × loci before #291). At 50 Mb a meiosis takes about 2.6 s, almost all of it finding the whole genome's homology between the two parents to place one crossover, which sampling (#102) addresses. `find_homology` per pair grows linearly in `first_mrca` mode (0.03, 0.15 and 1.9 s), but about as the square of the length in `closest_homologues` mode (0.07, 0.94 and 81 s), and `simplify` faster than linearly (0.2, 1.4 and 47 to 59 s), so these are what to profile next | #296 |
| `find_homology(mode="closest_homologues")` grew about as the square of the genome length (case `genome_length`: 0.07, 1.0 and 61 s per pair at 1, 5 and 50 Mb), as three steps took time proportional to everything traced so far, at every node: subtracting a short interval from the positions found so far scanned them from the start, adding an interval to a growing set sorted it again, and the check for stopping listed the whole stack first. Bisection (`intervals.subtract`, and the new `intervals.add`) and a lazy check give identical results in 0.05, 0.31 and 3.9 s, about linear, and leave the other modes and the existing cases unchanged (within about 3%) | #297 |
| `simplify()` grew faster than the genome length (case `genome_length`: 0.21, 1.2 and 47 s at 1, 5 and 50 Mb), as each iedge above a node was compared with every interval of material passing up, both growing with the length (170 million calls each to `min` and `max` at 50 Mb). Finding the intervals each iedge overlaps by bisection gives identical results in 0.17, 1.1 and 12.9 s, linear in the length. The existing cases `simplify_microsatellites` and `simplify_single_origin` came out about 5% slower in two runs, probably from bisecting the short lists that most nodes pass up, which was accepted to keep the code simple | #299 |
| `sample_resolve()` compared each iedge above a node with every interval of material passing up to it, as `simplify()` did before #299, so takes time proportional to their product: in a node with `n` separate intervals passed up through `n` iedges, 0.8 s for `n` = 2,000 and 12.7 s for 8,000. Finding the intervals that each iedge overlaps by bisection gives identical results in 0.02 and 0.09 s. In case `genome_length` (now also timing `sample_resolve`) nodes have few intervals, as they are merged before being passed up, so it was already about linear in the length, and is unchanged (0.048, 0.27 and 3.3 s at 1, 5 and 50 Mb before, 0.045, 0.27 and 3.2 s after) | #301 |
| Converting a tree sequence with microsatellites (`indels.from_tree_sequence`) spent most of its time making tskit objects for each site and mutation, in each of several passes over the sites, and for each edge (10 Mb: 5,000 sites, 69,000 mutations, 36,000 edges). Reading them once from the tables' columns gives identical output 30% faster: 3.0 to 2.06 s at 10 Mb, 16.8 to 11.8 s at 50 Mb. The rest is spread over mapping coordinates, adding rows and validation | #311 |
| Greedy chaining (`homology.chains`) repeats its dynamic programming once per chain, so takes time proportional to the number of chains times the number of blocks: with homologous microsatellite repeat units (#308), each unit gained or lost is a small block off the diagonal, and a chain of its own, so a simulation (case `genome_length`) took 2.2, 2.9 and 12 times as long as without them at 1, 5 and 50 Mb (594 s per generation at 50 Mb). Placing crossovers in blocks through which the longest path is long enough (`homology.longest_paths`, one pass along the links in each direction) makes it linear (about 10 times as long as without, at 1 and 5 Mb, the rest being the cost of tracing the units, #308), and is the same or faster than greedy chains elsewhere (interleaved runs: 0.86 to 1.02, 0.86 with a centromere of 40 units; 47.3 s per generation at 50 Mb, against 51.0). It allowed more crossovers in the simulations compared (10 more breaks in 4 of 90 single-origin pairs, none in microsatellite simulations), though where blocks overlap it can allow fewer, as greedy chains could follow a block's leftover prefix (#313). Finding the homology by closest homologues instead of `first_mrca`, so that the rule depends only on the homology near a break, costs 1.2 to 1.5 times as much (1.48 at 50 Mb), so is parked; dropping positions of `u` from tracing once they had found their closest homologues gave no gain | #310 |
| Placing crossovers by listing every allowed crossover found the homology of both whole genomes in every meiosis, so took almost all of a forward simulation's time, growing with the genome length (case `genome_length`: 0.65, 4.1 and 40.2 s per generation of 10 diploids at 1, 5 and 50 Mb). Proposing breaks and stabbing each with `find_homology_block` (#312), from a guess in proportion to the genomes' lengths, then walking along the chain of blocks one stab at a time, takes about a millisecond per crossover: 0.025, 0.063 and 0.39 s per generation (26, 65 and 102 times faster). What remains is mostly the simulator's bookkeeping, one entry per microsatellite per genome | #314 |
| Profiling `simplify` at 50 Mb (10 diploids from msprime, about 8 s even with nothing new to remove) found that every call re-traces the whole retained graph, mostly the founders' msprime ancestry, and rebuilds it row by row, and that building the output `Graph` re-checked each of its 339,376 mutations in a Python loop (2.3 s). Checking them with whole columns (finding the iedges above each node's mutations together, by bisection) takes 0.77 s. Sorting, the main cost in tskit (which edge buffering in fwdpy11 avoids), was only 0.5 s; partial simplification (re-tracing only the recent past) is considered in the simplification design note | #320 |
| Once crossovers were placed by sampling (#314), a meiosis at 50 Mb still took about 20 ms, almost all of it the forward microsatellite simulator's bookkeeping in Python: a list of all 25,000 loci built for each child, and each locus tested for a change. Keeping each genome's loci as arrays (a child's are two slices of its parents'), and drawing the number of changing loci at once, gives 1.04 ms per meiosis (21.1 ms on main; case `population_size`, 10 diploids), and about 1 ms at 30 and 100 diploids too (0.98, 1.15 ms). What dominates now is converting the founders (17, 27 and 54 s at 10, 30 and 100 diploids) and `simplify` (10.5 to 24 s, mostly the founders' msprime ancestry) | #319 |
| Adding small indels (`add_indels`, 10^-9 per position per generation, with its default lengths) to the founders of case `population_size` at 50 Mb gives about 6,800, 9,300 and 11,400 indels at 10, 30 and 100 diploids (against 25,000 microsatellites), and 1% more iedges. Medians of 3 interleaved runs, without and with indels: converting the founders 10.0 / 10.9, 20.0 / 21.1 and 47.1 / 51.7 s (6 to 10% slower); a meiosis 0.83 / 0.98, 0.72 / 0.93 and 0.80 / 0.90 ms (13 to 30% slower, probably as the extra shifts in coordinates make shorter blocks of homology to walk); `simplify` 13.7 / 14.1, 18.3 / 20.1 and 26.6 / 27.4 s (3 to 10%). So realistic small indels cost little, compared with the microsatellites | #323 |
| Placing crossovers by sampling (#314) walked along the chain of homology from a break, but ended the walk at the first block that wasn't colinear, usually a paralogous repeat unit within a microsatellite (where one genome has more units than the other), so long chains were rarely found. Skipping such blocks, as part of the gap, as the longest paths of `allowed_crossovers` do, gives about one proposal per crossover at any `min_chain_length` (`evaluation/chain_length.py`, 10 Mb, 10 diploids): 4.8 rather than 9.1 ms per crossover for chains of 20 kb, and 26 rather than 412 ms for 100 kb (which fell back to listing in 31% of crossovers). The cost is about 1.7 stabs per kb of chain, and about 70% of the blocks walked end at recombination breakpoints rather than shifts | #324 |
| Each `simplify` re-traced the founders' whole msprime-generated history, which doesn't change. Restricted simplification, with a `horizon` at the founders (nodes at or above it kept unchanged, copied as whole columns) takes 1.12, 1.39 and 2.0 s for 10, 30 and 100 diploids (case `population_size`, 50 Mb, medians of 3 interleaved runs), against 13.5, 18.3 and 26.2 s for a full `simplify` on main (12 to 13 times faster), keeping 26%, 22% and 1% more iedges (the founders' history, untrimmed). Merging adjacent iedges (`IEdgeTable.squash`) with whole columns rather than row by row made a full `simplify` 16% faster (11.3, 15.6 and 21.8 s) | #325 |
| Simplifying as the simulators go (`evaluation/simplify_intervals.py` and `evaluation/horizon_schedule.py`, from founders with an msprime-generated history). 100 generations of 50 diploids at 10 Mb took 14.5 s with restricted simplification every 10 generations, 16 s every 20, 18 s every 50, 23 s without simplifying until the end, and 28 s with full simplification every 10 generations. Restricted simplification never trims the founders' history, though a full one would remove 22% of it after 10 generations and 50% after 50 (200 diploids, 1 Mb), and 73 to 89% after 50 (10 or 30 diploids, 10 Mb). A full simplification costs 2 to 10 times as much as a restricted one, and an extra one after 50 of the 100 generations above cost more than it saved (16 to 17 s rather than 14.5 s), so full simplification is best done rarely. These depend on the population size, genome length and demography, so the docs give starting points rather than rules | #325 |
| Each stab of a walk along a chain traced both lineages in full. Reusing the steps of the last lineage whose spans still contain the new position (a cache in `find_homology_block`, one per crossover) makes crossovers with long chains 2 to 3 times faster (10 Mb, 20 diploids, 50 generations forward from msprime founders, then simplified): 0.37 rather than 0.76 ms for chains of 20 kb, and 1.78 rather than 4.70 ms for 100 kb | #332 |
| The history of the realistic settings of #333 (`compare_versions.py`, 2 interleaved rounds, medians: case `population_size`, 50 Mb, 100 generations forward from 10, 30, 100 and 300 diploid founders with an msprime-generated history, simplifying every 10 generations and fully at the end, chains of 20 kb; and case `genome_length`). In total, `population_size` took 80, 126, 329 and 1009 s with the walk fix (#324, simplifying fully every 10 generations), and 23, 50, 180 and 613 s on main. The walk fix made meioses 1.2 to 1.8 times faster than before it, more so in larger populations (0.0238 to 0.0132 s per meiosis at 300 diploids). Restricted simplification (#325) made the periodic simplifications 6 to 7 times cheaper (22.4 to 3.8 s at 300 diploids), but the founders' history is never trimmed, so the graph had about 2.4 times as many iedges at the end of the 100 generations (1.24 million against 0.51 million at 100 diploids), and meioses were 1.3 to 1.5 times slower, as was the final full simplification. So it took less time in total in small populations (26 rather than 80 s at 10 diploids), the same at 100 diploids, and more at 300 (1215 rather than 1009 s). The lineage cache (#332) made meioses about twice as fast (0.0193 to 0.0093 s at 300 diploids; 1.8 times faster per generation in `genome_length`), with identical results. In large populations, the cost of the untrimmed founders' history in each meiosis outweighs that of simplifying fully, so a full simplification early in a run, then restricted ones, may be best (to measure; #341 has since made full simplification about a third faster). The sizes of the results differ between versions that place crossovers differently (#335) | #324, #325, #332 |
| Profiling a full `simplify` (100 diploids, 50 Mb, 10 generations forward from msprime founders: 1.2 million iedges) found about 30% of its time passing material up through the iedges above each node: for each iedge, every lineage passing through the node was searched, and its position map composed, though 79% of the 10.4 million searches found nothing. The pieces a node passes up don't overlap, so one bisection per iedge, in a single list of them all, gives identical tables. A full simplification became 22% faster in case `genome_length` (0.97 rather than 1.26 s at 5 Mb) and 32 to 38% faster in case `population_size` (`simplify_final`: 5.7, 6.9 and 9.9 s rather than 9.1, 10.1 and 14.6 s for 10, 30 and 100 diploids; 2 interleaved rounds with `compare_versions.py`); restricted simplification, which traces little, 5% faster. What is left grows with the size of the graph kept, mostly per-row work in Python (see incremental simplification in the simplification design note) | #341 |
| Tracing a lineage checked the iedge table's validity flags (with `enum.Flag` operations) at every step: 3.1 million checks, half the time of a generation of 2000 meioses in a profile (1000 diploids, 50 Mb, from msprime founders). Checking the flags once per lineage, and at each step only that the node's iedges are validated rows, made a generation 28% faster (8.8 rather than 12.25 s; 100 msprime founders expanded to 1000 diploids, 50 Mb, chains of 20 kb, 2 interleaved runs each, identical iedges). At 10,000 diploids (from 1000 founders) a generation took 150 to 170 s before this, about 7.4 ms per meiosis, as at 1000 | #343 |
| Converting msprime founders with indels and microsatellites (`indels.from_tree_sequence`) found every node's state at every site with gaps, recording each node's gaps that differ from the ancestral state: time and memory proportional to the sites times the nodes per tree, as microsatellites differ between most genomes. All of `run_from_tree_sequence` (the conversion, the founders' microsatellite loci, and setting up the simulator) took 139 s at 300 diploids and 784 s at 1000 (50 Mb, a microsatellite every 2 kb, as case `population_size`). Keeping each node's offset from the ancestral gaps lazily, in a single sweep (a mutation's change added once at its node, for the whole subtree), gives identical tables. Timing `_from_alignment_tree_sequence` alone (after `_expand_microsatellites`, without the loci), it takes 19.1 rather than 621 s at 1000 diploids and 50 Mb (peak memory of the whole script 4.7 rather than 8.4 GB), 2.9 rather than 20.9 s at 300 diploids and 10 Mb, and 37 s (2.2 GB) at 10,000 diploids and 50 Mb. The founders' microsatellite loci (`_microsatellite_loci`, a tuple per sample and microsatellite) are then the largest cost: 40 s at 1000 diploids | #344 |
| The founders' microsatellite loci from msprime (`indels._microsatellite_loci`) were a list of `(start, unit_length, num_units)` tuples per sample and microsatellite, converted back to arrays by `run_from_graph`. Filling arrays instead (samples × microsatellites, decoding only the sites with gaps or microsatellites) and handing them over as `Loci` gives identical loci, and `_microsatellite_loci` alone takes 2.4 rather than 42.4 s at 1000 diploids (50 Mb, a microsatellite every 2 kb; peak memory 0.8 rather than 3.0 GB more), and 40.7 s at 10,000 diploids (5.2 GB more), where the tuples would have been 500 million | #345 |
| The simulators validated once per generation, so while a generation was built its rows weren't validated, and tracing a lineage checked each node's rows at every step (4.9 s of a 23 s generation in a profile). Validating after each child genome's iedges are added (incremental, so only its rows: 0.27 s for 2000 calls) keeps every row validated, so the check takes its fast path: a generation of 2000 meioses (100 msprime founders expanded to 1000 diploids, 50 Mb, chains of 20 kb) took 8.0 rather than 9.0 s (medians of 5 interleaved runs each, identical iedges) | #346 |
| Each genome's microsatellite loci were int64 starts and numbers of units (400 KB per genome with 25,000 microsatellites). Keeping the starts as int32 offsets from a reference start per locus shared by all genomes (so chromosomes can be any length), and the numbers of units as int32, brought the peak memory footprint (`/usr/bin/time -l`, which counts the compressed memory that RSS misses on macOS) of 10,000 diploids from 10,000-diploid msprime founders (50 Mb, a microsatellite every 2 kb: the founders, one generation of 20,000 meioses, and a restricted and a full simplification) from 20.2 to 13.3 GB, with the same speed: conversion with loci 66 s, a generation 116 s, a full simplification 43 s | #347 |
| Walking a chain from a proposed crossover stabbed every block, and stepped past paralogous repeat units one at a time (about 4 stabs each), as a chain's length was the sum of its blocks' lengths. Measuring a chain by the stretch of `u` it spans (including its gaps, whose contents then don't matter), and stabbing first at the far end of the largest gap allowed, which skips anything shorter than `max_gap` in one stab, halved the stabs: `evaluation/chain_length.py` (10 Mb, 10 diploids) 16.5 rather than 33.3 stabs and 0.96 rather than 2.43 ms per crossover for chains of 20 kb, 85 rather than 180 stabs and 4.3 rather than 12.9 ms for 100 kb. One generation of 1,000 diploids from msprime founders (10 Mb, a microsatellite every 2 kb, chains of 20 kb): 1.86 rather than 4.17 ms per meiosis, 19.6 rather than 38.9 stabs. Most remaining stabs cross recombination breakpoints in the ancestry, where the offset continues, which can't be skipped without knowing the ancestry above them | #350 |
| Before building incremental simplification (simplification design note), how much of a fully simplified graph changes when it is simplified again 10 generations later (`simplify_changes.py`, 50 Mb, settings of case `population_size`). Early in a run, much of it: 53 to 70% of the iedges were unchanged over generations 10 to 50 with 100 diploids (59 to 73% with 300), most of the changes being the founders' history trimmed as its clades died out, which any method must do. From about 100 generations, 85 to 90% were unchanged (100 diploids, to 200 generations): about 4 times less work than a full simplification. Remeasured after #350's faster crossovers, timing each round (10 generations, then a full simplification): simplification took 74 to 79% of a round at 100 diploids, 35 to 38% at 1,000 and 13 to 14% at 10,000, with 54 to 89%, 62 to 73% and about 56% of the iedges unchanged. Skipping them all would save at most about 60%, 25% and 7% of a run: most where runs are already quick (200 generations at 100 diploids take about 3 minutes), and little at the target scale, where the meioses dominate. Not enough to justify its complexity for now | #342 |
| `sample_resolve()` became `simplify(iedges_only=True)` (one traversal rather than two), renamed `trim_to_ancestry()`. On a forward simulation (100 msprime founders, 5 Mb, 10 generations: 113,000 iedges, 84,000 kept, identical counts) it took 0.71 to 0.79 s rather than 0.50 to 0.52 s (min of 3, two interleaved runs each), from the general per-row work of `simplify()` (composing position maps for each key); the default `simplify()` was unchanged (1.28 to 1.30 s). Accepted, as `sample_resolve()` isn't used on the simulators' critical path | #352 |
| Placing crossovers by sampling (`sample_crossover`) rather than by listing every allowed crossover (`allowed_crossovers`), in the scaling cases (new variant `giglib_sampling` of `wright_fisher.py`, which makes the same random choices as the others, so gives the same genealogy). Crossovers, per meiosis (fastest of 3): listing about 300 µs, whatever the population size (286 to 304 µs for 100 to 3,000 genomes), growing with depth from 267 to 1,874 µs (20 to 540 generations deep); sampling about 50 µs (50 to 53 µs), growing only from 48 to 81 µs. Extrapolated to 100,000 genomes at equilibrium: listing about 80 ms per meiosis, sampling about 220 µs, and the whole simulation with sampling about 320 µs per meiosis (about 30 s per generation), simplifying being most of the rest (about 160 µs). So sampling removes most of the growth with depth that the measurements in #272 showed; the constant costs (sampling and simplifying, in Python) are what remain. The genomes are short and have no structural variants, so every sampled crossover is allowed at its first proposal | (this PR) |
