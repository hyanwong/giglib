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

(sec_design_indexes)=

# Indexes of the tables

**Status: Implemented** (the indexes as they are now: arrays indexed by node ID and chromosome for
the iedges by child, by parent, and the mutations by node, {pr}`417`); **Deferred** (an index of
iedges by parent on the tables, until a simulation needs to trace down as it runs; {issue}`392`).
The indexes that the tables and graphs keep, so that
algorithms needn't scan whole tables: how each is kept up to date, when it can be trusted, and
which traversals of the graph use it. Related: {ref}`sec_design_tracing` (tracing up the graph, the
main use of the index of iedges by child), {ref}`sec_design_storage` (how the tables store their
data), {ref}`sec_validation` (the flags, and {ref}`validated rows <sec_validation_validated_rows>`).
The *homology index* ({ref}`sec_design_homology_index`) is a different thing: a proposed lookup of
the homology between genomes, rather than an index of the rows of a table.

## Summary

- **Iedges by child** (`IEdgeTable._child_rows`), for tracing *up* the graph: kept up to
  date by the tables as each row is added, and trusted for the validated rows.
- **Mutations by node** (`MutationTable._node_rows`), for finding a node's mutations, e.g.
  when decoding alleles: kept up to date by the tables.
- **Iedges by parent** (`Graph._iedge_map_sorted_by_parent` and `Graph._parent_rows`), for
  tracing *down* the graph: only built when a {class}`~giglib.Graph` is created, so there is none
  on tables that are still being added to.
- **Sample IDs**, cached when a {class}`~giglib.Graph` is created.

All three are the same structure, `_RowRanges` ({ref}`below <sec_design_indexes_structure>`). For
iedges by parent, the ranges are of a sorted permutation of the iedges, rather than of the rows.

## A step up or down, by example

The indexes are what make a single step through the graph cheap. Here `c1` inherits positions 0
to 100 of `p` unchanged, and `c2` an inverted copy of `p`'s positions 50 to 100:

```{code-cell}
import giglib as gigl

tables = gigl.Tables()
p = tables.nodes.add_row(time=1)
c1 = tables.nodes.add_row(time=0)
c2 = tables.nodes.add_row(time=0)
tables.iedges.add_row(c1, p, child_right=100)
tables.iedges.add_row(c2, p, child_left=0, child_right=50, parent_left=100, parent_right=50)
gig = tables.graph()
```

**Up:** the iedge above position 10 of `c2` is found by a lookup of `c2`'s iedges on chromosome 0
in the index by child, then a binary search of their `child_left` (each position has at most one
parent). Its parent, and the position there, are the step up:

```{code-cell}
iedge = gig.iedges[gig.tables.iedges.id_for_child_at(c2, 10, chromosome=0)]
print(f"Above: node {iedge.parent}, position {iedge.transform_position(10, gigl.Const.ROOTWARDS)}")
```

The same works on tables during a simulation, for the validated rows
({meth}`~giglib.tables.IEdgeTable.id_for_child_at`, with {class}`~giglib.PositionMap` for the
position), and {meth}`~giglib.Tables.lineage` repeats it to the top.

**Down:** a position can have several children, so the step down reads all of `p`'s iedges on
chromosome 0, from the index by parent, and keeps those whose parent interval contains the
position:

```{code-cell}
x = 60
for iedge in gig.iedges_for_parent(p, chromosome=0):
    if iedge.parent_min <= x < iedge.parent_max:
        print(f"Below: node {iedge.child}, position {iedge.transform_position(x, gigl.Const.LEAFWARDS)}")
```

This reads every iedge of the parent on that chromosome, rather than bisecting, as a parent's
iedges can overlap (several children inherit the same positions), so it costs time in proportion
to the parent's iedges. It needs a {class}`~giglib.Graph`, as only a graph has the index by parent.

(sec_design_indexes_structure)=

## The structure: arrays by node and by chromosome

`_RowRanges` keeps, for each node, the first of its rows and one more than its last, and the same
for each node *and chromosome*, whether or not the rows are adjacent:

- **By node:** two `int64` arrays indexed by node ID (an end of 0 means no rows), for lookups of
  all a node's rows (e.g. {meth}`~giglib.tables.IEdgeTable.ids_for_child` without a chromosome).
- **By node and chromosome:** two 2-D `int64` arrays, with a row for each node and a column for
  each chromosome, for the lookups on one chromosome needed at every step of a trace. A lookup is
  two reads, whatever the number of chromosomes, and the chromosomes a node has rows on are the
  columns with an end above 0.

If a node's rows are adjacent (on a chromosome), the range lists exactly them, which the caller
checks with the validity flags, as before. The ranges by chromosome need less: a node's rows on
each chromosome must be adjacent, but needn't be ordered by chromosome.

**Keeping it up to date** takes constant time per row: the first row of a node (or node and
chromosome) sets its range to that row alone, and each later row moves the end to just after it.
The arrays grow by doubling as rows of larger node IDs are added. A row on a chromosome beyond the
columns widens the 2-D arrays to it, copying them: rare (a new chromosome), so the copy doesn't
matter, and the check is a single comparison, `0 <= chromosome < width`, made for each row anyway.
The same comparison catches a negative chromosome, which is refused when the row is added (as numpy
would silently take it as counting from the last column), as negative node IDs are.

**Memory:** 16 bytes per node, plus 16 per node and chromosome, up to the largest chromosome ID, so
chromosomes should be numbered 0, 1, 2, ... A chromosome ID of 30,000 would cost 480 kB *per node*.
In a simulation, every genome has every chromosome, so for the iedges there is little waste. For
the mutations there is more, as most nodes have no mutations: at 23 chromosomes, 384 bytes per
node, or about 4 GB for 10⁷ nodes, for each of a Graph's three indexes. That is accepted, for simplicity
and speed; `int32` arrays would halve it, if needed.

**Measured** (timed directly, alternating the versions, on a GIG from msprime with 189,882 iedges,
and with the same iedges on 4 chromosomes; see the findings table in `evaluation/README.md`):
against the *runs* it replaced (below), a lookup on one chromosome (`range`, timed alone) took 330
to 355 ns rather than 575 to 714 ns, so it is as fast as the earlier lookup with no chromosomes to
choose between (350 to 400 ns). `ids_for_child` and `iedges_for_parent` on one chromosome were 0.3
to 0.8 µs faster with one or four chromosomes, lookups of all a node's rows took the same time, and
the indexes took about the same memory (the parent index 3.7 rather than 3.9 MB with 1 chromosome,
11.5 rather than 10.7 MB with 4).

**Alternatives.**

- **A binary search of the chromosome column,** within the node's rows (as before {pr}`416`): no
  more memory, but a few microseconds per lookup with several chromosomes.
- **The *runs* of each node's rows on one chromosome** ({pr}`416`, replaced by {pr}`417`): the
  stretches of adjacent rows with the same node and chromosome, in the order of the rows, with
  the index of each node's first run. With rows on chromosomes 0, 1, 2, ..., chromosome `c` is the
  node's first run plus `c`, and otherwise its runs are searched. Memory in proportion to the runs
  rather than to nodes times chromosomes, but more code, and lookups on one chromosome about 60%
  slower than the arrays, as each reads more values.
- **A separate index for each chromosome, in a dict keyed by chromosome:** the same memory as the
  2-D arrays, with a dict lookup added to each.

## Iedges by child

A `_RowRanges` ({ref}`above <sec_design_indexes_structure>`), by child and child chromosome. As an
array can't be indexed by a negative ID, a row with a negative child ID or child chromosome is
refused when it is added (rather than by validation). The index is used by
{meth}`~giglib.tables.IEdgeTable.ids_for_child` and by every algorithm that traces up the graph
(see {ref}`sec_design_tracing`). It replaced a dict of dicts, `{child: {chromosome: [start, end]}}`,
which cost about 444 bytes per child, against 16 ({issue}`392`).

Methods that ask which chromosomes a child has
({meth}`~giglib.tables.IEdgeTable.chromosomes_as_child`, `edges_exist_for_child`) read the columns
of the child's row of the index, which record each chromosome with rows whether or not they are
adjacent, so work before validation too.

### Keeping it up to date

Adding a row ({meth}`~giglib.tables.IEdgeTable.add_row`) updates the index in constant time: the
first row of a child (on a chromosome) sets its range to that row alone, and each later row moves
the end of the range to just after it. So the range always runs from the first row of the child to
its last. It only lists exactly the child's rows if they are adjacent (with no
rows of other children between them), and only lists them in order of position if they were added
in that order. These are requirements recorded by the validity flags
({data}`~giglib.ValidityFlags.IEDGES_FOR_CHILD_ADJACENT`, and the order by chromosome and then by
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

The equivalent for mutations, using the same `_RowRanges`, by node and chromosome (so a row with a
negative node ID or chromosome is refused when it is added). It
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
child, by parent and parent chromosome). It is only built when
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
| Down, one step ({meth}`~giglib.Graph.iedges_for_parent`) or from a node to all its descendants ({meth}`~giglib.Graph.trace_down`) | Iedges by parent | No: needs a {class}`~giglib.Graph` |

Tracing up suits forward simulation, as the index it needs is kept by the tables as rows are
appended (see {ref}`sec_design_tracing`). Tracing down *during* a simulation (e.g. propagating
annotations down from their origins to the current genomes, to choose which features mutate, see
{ref}`sec_design_annotations`) would need the index of iedges by parent on the tables, which is
deferred (below).

## Open questions

Simplicity, and ease of porting to a compiled core (see {ref}`sec_design_storage_core`), come
before cleverness.

- **An index of iedges by parent on the tables** (deferred, {issue}`392`). Nothing needs it yet: the
  simulators only trace down once, when rebuilding a cache, through a {class}`~giglib.Graph`. When
  a simulation needs to trace down as it runs, the part of making a `Graph` that builds the index
  (`Graph._build_parent_index()`, which only reads the iedge columns and the node times) can be
  made a function of the tables, used both by a `Graph` and, on demand, by the tables, which would
  discard it when it is out of date. That needs a record of when existing iedge rows change (by
  sorting, simplifying, squashing or clearing), like the node table's version (see
  {ref}`sec_validation_incremental`), which the iedge table doesn't have yet; and, as the index is
  sorted by the parents' times, the node table's version too. Rebuilding takes time O(E log E) for
  E iedges; keeping it up to date between rebuilds (e.g. a sorted index plus the rows added since,
  or a linked list of each parent's iedges) should wait until rebuilding shows up in measurements.
- **Benchmarks with several chromosomes.** The benchmarks in `evaluation/` simulate one
  chromosome, so the indexes with several chromosomes
  ({ref}`above <sec_design_indexes_structure>`) have only been measured on lookups, not in a whole
  simulation. A case with several chromosomes would show it.
