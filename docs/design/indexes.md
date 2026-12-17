(sec_design_indexes)=

# Indexes of the tables

**Status: Implemented** (the indexes as they are now, including flat arrays for the indexes of
iedges by child, by parent, and of mutations by node, and the runs of each node's rows on one
chromosome, {pr}`416`); **Proposed** (an index of iedges by parent on the tables, {issue}`392`). The indexes that the tables and graphs
keep, so that algorithms needn't scan whole tables: how each is kept up to date, when it can be
trusted, and which traversals of the graph use it. Related: {ref}`sec_design_tracing` (tracing up
the graph, the main use of the index of iedges by child), {ref}`sec_design_storage` (how the
tables store their data), {ref}`sec_validation` (the flags, and
{ref}`validated rows <sec_validation_validated_rows>`). The *homology index*
({ref}`sec_design_homology_index`) is a different thing: a proposed lookup of the homology between
genomes, rather than an index of the rows of a table.

## Summary

- **Iedges by child** (`IEdgeTable._child_rows`), for tracing *up* the graph: kept up to
  date by the tables as each row is added, and trusted for the validated rows.
- **Mutations by node** (`MutationTable._node_rows`), for finding a node's mutations, e.g.
  when decoding alleles: kept up to date by the tables.
- **Iedges by parent** (`Graph._iedge_map_sorted_by_parent` and `Graph._parent_rows`), for
  tracing *down* the graph: only built when a {class}`~giglib.Graph` is created, so there is none
  on tables that are still being added to.
- **Sample IDs**, cached when a {class}`~giglib.Graph` is created.

All three are the same structure, `_RowRanges`: two flat arrays, of 16 bytes per node in all, with
the *runs* of each node's rows on one chromosome, so that its rows on a chromosome are found without
a search ({ref}`below <sec_design_indexes_runs>`). For iedges by parent, the ranges are of a sorted
permutation of the iedges, rather than of the rows.

(sec_design_indexes_runs)=

## Rows on one chromosome: runs

**Status: Implemented** ({pr}`416`)

A node's rows on one chromosome are needed at every step of a trace (e.g.
{meth}`~giglib.tables.IEdgeTable.ids_for_child` with a `chromosome`). The ranges above give all of a
node's rows; those on one chromosome are a part of them, which, once the rows are adjacent and
ordered by chromosome (as the validity flags record), is a single stretch. To find it without a
search, `_RowRanges` also keeps the *runs* of rows:

- **A run** is a stretch of adjacent rows with the same node and the same chromosome. The runs are
  kept in the order of the rows, as two arrays: the first row of each run, and its chromosome.
  They end where the next run starts.
- **For each node,** the index of its first run, in a third array indexed by node ID (beside the
  first and last rows).

If a node's rows are adjacent and ordered by chromosome, its runs follow each other, one for each
of its chromosomes, in order. So:

- **The usual case takes constant time.** If the node has rows on chromosomes 0, 1, 2, ..., as a
  genome inheriting every chromosome does, its rows on chromosome `c` are its first run plus `c`.
  A lookup reads that run, checks that its chromosome is `c` and that it is one of the node's runs,
  and returns it: a few reads of single values, whatever the number of chromosomes.
- **Otherwise,** e.g. a node with rows on only some chromosomes, the node's runs are read in order
  until chromosome `c` (or a later one) is reached: a search among a few runs, not among all the
  node's rows.
- **Which chromosomes a node has** are the chromosomes of its runs, without looking at its rows.

As for the ranges, the runs are only correct once the rows are adjacent and ordered by chromosome,
which the caller checks with the validity flags: before that, they record what was added, but a
node's runs needn't follow each other.

**Keeping them up to date** takes constant time per row, as rows are appended in order: a row
continues the last run if it has the same node and chromosome as the row just before it, and
otherwise starts a new one (the arrays grow by doubling). Adding a block of rows does the same for
all of them at once, continuing the last run if the block's first row continues it. Rebuilding the
index (e.g. after sorting) builds the runs again, and renumbering nodes leaves them unchanged, as
they are of the same rows.

**Memory:** 16 bytes per run (two `int64` values), and 8 per node for the first run, so in
proportion to the runs, not to nodes times chromosomes. For the iedges, there is about one run per
node and chromosome; for the mutations, only one per chromosome on which a node has mutations, as
most nodes have none on most chromosomes.

**Measured** (timed directly, alternating the versions, on a GIG from msprime with 189,882 iedges,
and with the same iedges on 4 chromosomes; see the findings table in `evaluation/README.md`): with
4 chromosomes, a lookup on one chromosome took about half the time it did with a binary search of
the chromosome column (`ids_for_child` 2.5 to 2.8 µs rather than 4.6 to 5.1 µs, `iedges_for_parent`
1.4 to 1.5 µs rather than 3.2 to 3.6 µs), the same as with one chromosome. With one chromosome, where
no search was needed before either, the lookup itself (`range`, timed alone) took 540 to 590 ns
rather than 350 to 400 ns, as it reads one more value and a few more attributes. A generation of the
forward microsatellite simulator from msprime founders makes about 15,600 such lookups in 0.16 s,
so that is about 3 ms, or 2%, while with several chromosomes the runs save about 2 µs a lookup. The
indexes take slightly more memory (the parent index 3.9 rather than 3.0 MB, with 1 chromosome), and
building them took the same time. Getting back to the four reads of a search-free lookup with one
chromosome would need more arrays for each node (e.g. the chromosome and end of its first run),
which is more machinery for about 2%, and a difference that a compiled core wouldn't have.

**Alternatives.** A binary search of the chromosome column, within the node's rows, as before,
needs no more memory, but costs a few microseconds for every lookup once there are several
chromosomes. A separate `_RowRanges` for each chromosome, in a dict keyed by chromosome, also avoids
the search, but would be kept alongside the arrays for whole nodes (needed for lookups over all
chromosomes, and before the rows are sorted), so adding a row would update both, and would cost 16
bytes per node for every chromosome, whether or not the node has rows on it, which doesn't suit the
mutations.

## Iedges by child

A `_RowRanges`: two `int64` arrays indexed by node ID: the first row of each child, and one more than its last (an
end of 0 means that it has no rows). They grow by doubling as rows of larger child IDs are added,
and as an array can't be indexed by a negative ID, a row with a negative child ID is refused when it
is added (rather than by validation). The index is used by
{meth}`~giglib.tables.IEdgeTable.ids_for_child` and by every algorithm that traces up the graph
(see {ref}`sec_design_tracing`). It replaced a dict of dicts, `{child: {chromosome: [start, end]}}`,
which cost about 444 bytes per child, against 16 ({issue}`392`).

**The rows on a chromosome** are found from the runs ({ref}`above <sec_design_indexes_runs>`),
which needs the child's rows to be adjacent and ordered by chromosome, as the validity flags
record. Methods that ask which chromosomes a child has
({meth}`~giglib.tables.IEdgeTable.chromosomes_as_child`, `edges_exist_for_child`) look at the rows
from its first to its last, which include all its rows whether or not they are adjacent, so work
before validation too.

### Keeping it up to date

Adding a row ({meth}`~giglib.tables.IEdgeTable.add_row`) updates the index in constant time: the
first row of a child sets its range to that row alone, and each later row moves the end of the
range to just after it. So the range always runs from the first row of the child to its last. It only lists exactly the child's rows if they are adjacent (with no
rows of other children between them), and only lists them in order of position if they were added
in that order. These are requirements recorded by the validity flags
({data}`~giglib.ValidFlags.IEDGES_FOR_CHILD_ADJACENT`, and the order by chromosome and then by
`child_left`), so the index itself never needs checking: methods that use it require the flags
instead. Nothing about the index depends on node times, so it doesn't need the iedges to be ordered
by child time.

Operations that reorder or remove rows ({meth}`~giglib.Tables.sort`,
{meth}`~giglib.tables.IEdgeTable.squash`, {meth}`~giglib.Tables.simplify`,
{meth}`~giglib.tables.IEdgeTable.clear`) rebuild the index from their output, and those that
renumber nodes ({meth}`~giglib.Tables.remove_non_ancestral_nodes`) renumber its entries. Existing rows
can't otherwise be edited (the columns are read-only), so the index can't become stale.

### Validated rows and the index

{meth}`~giglib.Tables.validate` only checks the rows added since it was last called (see
{ref}`sec_validation_incremental`). The index makes this possible for the requirement that a
child's iedges are adjacent: a new row only breaks it if its child already has rows before the new
ones (other than in the row just before them), which the index shows without scanning the table.

Tracing on tables during a simulation relies on the validated rows. An algorithm that traces up the
graph checks that the flags it needs hold for the validated rows, and then, at each node it reaches,
that all that node's rows are validated (the end of its range in the index is no more than
{attr}`~giglib.tables.IEdgeTable.num_validated`). If they are, its range in the index lists exactly
its rows, in order, however many rows have been added since: they were adjacent and ordered when
validated, and appending rows can't change them. If a row has been added to a node since, the end of
its range has moved past the validated rows, and the algorithm stops with an error, rather than
reading rows that may not be adjacent.

So the answer to "how can an algorithm on tables trust the index?" is that the index is always an
accurate record of each child's first and last rows, and the flags, together with this check of
each node, say when that record lists exactly the child's rows. In a forward simulation, validating
once per generation is enough: tracing then reads only the parents and their ancestors, whose rows
are all validated, while the iedges of the new generation are added (see
{ref}`sec_validation_choosing`).

## Mutations by node

The equivalent for mutations, using the same `_RowRanges` (so the rows of a node on a chromosome
are found from its runs in the same way, and a row with a negative node ID is refused when it is added). It
replaced a dict of dicts, as the index of iedges by child did ({issue}`392`). It is updated as each
row is added, with an internal flag
(`_node_ranges_valid`) recording whether mutations are still grouped by node, and ordered by
chromosome then position within each node. It is rebuilt when rows are reordered or removed (e.g.
by sorting), when copying, and (as a safeguard against edits through the internal arrays) when a
{class}`~giglib.Graph` is created. It is used by `ids_for_node()`, and when decoding alleles (via
`_range_for_node()`, which avoids creating an array of IDs).

## Iedges by parent

A permutation of the iedges, sorted by parent (by parent time, then ID, then parent chromosome and
position), and the range of that permutation for each parent (a `_RowRanges`, as for the iedges by
child, whose runs are of the parent chromosomes of the iedges in that order, so a parent's iedges
on one chromosome are found from its runs). It is only built when
a {class}`~giglib.Graph` is created, from the validated tables, and is used by
{meth}`~giglib.Graph.iedges_for_parent` and by algorithms that trace down the graph.

Tracing down is needed less often than tracing up during a simulation, which is why the tables
don't keep this index: finding the homology between two genomes, and placing crossovers, trace up
from each (see {ref}`sec_design_finding_homology`), and tracing down (e.g. to find a node's
descendants) is done on a {class}`~giglib.Graph`. Unlike the index by child, it can't be kept up to
date in constant time per row, as a new row's place in it depends on its parent, not on the order
in which rows are added.

## Tracing up and tracing down

| Traversal | Index | Available on tables during a simulation? |
|---|---|---|
| Up, one position at a time ({meth}`~giglib.Tables.lineage`, {meth}`~giglib.Tables.find_homology_block`) | Iedges by child, plus a binary search of `child_left` | Yes, for the validated rows |
| Up, whole genomes ({meth}`~giglib.Tables.find_homology`, {meth}`~giglib.Tables.simplify`) | Iedges by child | Yes, for the validated rows |
| Down ({meth}`~giglib.Graph.iedges_for_parent`, and algorithms on a graph) | Iedges by parent | No: needs a {class}`~giglib.Graph` |

Tracing up suits forward simulation, as the index it needs is kept by the tables as rows are
appended (see {ref}`sec_design_tracing`). Tracing down *during* a simulation (e.g. propagating
annotations down from their origins to the current genomes, to choose which features mutate, see
{ref}`sec_design_annotations`) would need the index of iedges by parent on the tables, which is one
of the proposals below.

## Open questions

These are proposed in {issue}`392`, to be done in small steps, each measured before and after.
Simplicity, and ease of porting to a compiled core (see {ref}`sec_design_storage_core`), come
before cleverness.

- **An index of iedges by parent on the tables,** built on demand (rather than kept up to date) by
  the same code that a {class}`~giglib.Graph` uses, and discarded when the iedges change. That needs
  a record of when existing iedge rows change (by sorting, simplifying, squashing or clearing), like
  the node table's version (see {ref}`sec_validation_incremental`), which the iedge table doesn't
  have yet. Rebuilding takes time O(E log E) for E iedges; keeping it up to date between rebuilds
  (e.g. a sorted index plus the rows added since, or a linked list of each parent's iedges) should
  wait until rebuilding shows up in measurements.
- **Benchmarks with several chromosomes.** The benchmarks in `evaluation/` simulate one
  chromosome, so the gain from the runs ({ref}`above <sec_design_indexes_runs>`) has only been
  measured on lookups, not in a whole simulation. A case with several chromosomes would show it.
