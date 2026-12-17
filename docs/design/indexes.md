(sec_design_indexes)=

# Indexes of the tables

**Status: Implemented** (the indexes as they are now, including flat arrays for the indexes of
iedges by child, by parent, and of mutations by node); **Proposed** (an index of iedges by parent on the
tables, {issue}`392`). The indexes that the tables and graphs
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

All three are the same structure, `_RowRanges`: two flat arrays, of 16 bytes per node in all. For
iedges by parent, the ranges are of a sorted permutation of the iedges, rather than of the rows.

## Iedges by child

A `_RowRanges`: two `int64` arrays indexed by node ID: the first row of each child, and one more than its last (an
end of 0 means that it has no rows). They grow by doubling as rows of larger child IDs are added,
and as an array can't be indexed by a negative ID, a row with a negative child ID is refused when it
is added (rather than by validation). The index is used by
{meth}`~giglib.tables.IEdgeTable.ids_for_child` and by every algorithm that traces up the graph
(see {ref}`sec_design_tracing`). It replaced a dict of dicts, `{child: {chromosome: [start, end]}}`,
which cost about 444 bytes per child, against 16 ({issue}`392`).

**The rows on a chromosome** are found from the `child_chromosome` column, within the child's rows
(which needs them to be adjacent and ordered by chromosome, as the validity flags record). If the
first and last of them are on the chromosome, so are all of them, which is always the case with a
single chromosome, so needs no search; otherwise, a binary search of the column finds them (which
took about 2.9 µs, against well under a microsecond for the rest of a step of a trace, so is kept off
the usual path). Methods that ask which chromosomes a child has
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
are found in the same way, and a row with a negative node ID is refused when it is added). It
replaced a dict of dicts, as the index of iedges by child did ({issue}`392`). It is updated as each
row is added, with an internal flag
(`_node_ranges_valid`) recording whether mutations are still grouped by node, and ordered by
chromosome then position within each node. It is rebuilt when rows are reordered or removed (e.g.
by sorting), when copying, and (as a safeguard against edits through the internal arrays) when a
{class}`~giglib.Graph` is created. It is used by `ids_for_node()`, and when decoding alleles (via
`_range_for_node()`, which avoids creating an array of IDs).

## Iedges by parent

A permutation of the iedges, sorted by parent (by parent time, then ID, then parent chromosome and
position), the parent chromosome of each iedge in that order, and the range of that permutation for
each parent (a `_RowRanges`, as for the iedges by child: a parent's range on one chromosome is found
by a binary search of the chromosomes, unless all its iedges are on one). It is only built when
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
- **Faster lookups on genomes with several chromosomes.** A node's rows on a chromosome are found
  with no search only if all its rows are on that chromosome. With several chromosomes, each child
  has iedges on all of them, so every lookup by chromosome is a binary search (about 3 µs, slower
  than the dicts that the flat arrays replaced). The same holds for the index of iedges by parent
  ({pr}`415`): with 4 chromosomes, flat arrays made a {class}`~giglib.Graph` 1.6 times faster to
  create, with a parent index of a fifth of the memory, but a lookup of a parent's iedges on one
  chromosome took about 3.3 µs rather than 1.2 µs. As simulations of transposable elements need
  several chromosomes, this is worth doing for both indexes together. An alternative to arrays for
  each chromosome is to index where the chromosome changes within each node's range: an array with
  an entry for each run of a node's rows on one chromosome (its first row and its chromosome), and
  for each node the index of its first run. If a node's chromosomes are 0, 1, 2, ... in order,
  chromosome `c` is then its first run plus `c`, checked in constant time, with a search only among
  the node's few runs otherwise. That takes memory in proportion to the runs, not to nodes times
  chromosomes, so suits the mutations too, and can be kept up to date in constant time as rows are
  appended (a row either extends its node's last run or starts a new one). A `_RowRanges` for each chromosome, in a dict keyed
  by chromosome, would avoid the search, but would be kept alongside the arrays for whole nodes
  (which are needed for lookups over all chromosomes, e.g. `ids_for_child(u)`, and before the rows
  are sorted), so adding rows would update both. Each chromosome's arrays would cost 16 bytes per
  node, which suits the iedges (most nodes have rows on every chromosome) better than the mutations
  (most nodes have none on most chromosomes). The benchmarks so far simulate one chromosome, so the
  first step is a case with several, to see whether the search costs time in a real run.
