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

(sec_design_tracing)=

# Tracing up the graph

**Status: Implemented.** How a position is traced from a genome up to its ancestors quickly, on
tables that are still being added to (e.g. during a forward simulation), and why this suits
forward simulation. Related: {ref}`sec_design_storage` (the indexes), {ref}`sec_validation` (the
flags, and {ref}`validated rows <sec_validation_validated_rows>`),
{ref}`sec_design_finding_homology` (algorithms built on tracing), {ref}`sec_design_performance`.

## Summary

- **Each position of a genome has at most one parent** (the requirement
  {data}`~giglib.ValidFlags.IEDGES_FOR_CHILD_NONOVERLAPPING`), so tracing a position up the graph
  follows a single path. Each step finds the iedge above the current node that contains the
  position, and maps the position through it into the parent.
- **A step needs the iedges above a node, in order.** The iedges table keeps an index of the rows
  of each child (`IEdgeTable._id_range_for_child`), updated as each row is added, and within
  those rows the iedge containing a position is found by binary search of their `child_left`
  values.
- **The index is only meaningful if each child's iedges are adjacent, and ordered**, which the
  validity flags record. They needn't hold for the whole table: they hold for the validated rows,
  and a node is only traced through if all its rows are validated. So algorithms can trace through
  older genomes while new rows are being added, without validating each one.
- **This suits forward simulation,** in which a child's iedges are all added at once, when it is
  born, so they are adjacent by construction, and in order if the simulator adds them in order of
  chromosome and then of position (as it naturally does), and only ever appended. It suits
  backward (coalescent) simulation less well, as a node's iedges are found piecemeal and would
  need sorting first. So _giglib_ is aimed mainly at forward simulation, unlike _tskit_.

## A step up

Here, a child `C` inherits from two parents, `P` and `Q`, with two crossovers, and another child,
`D`, inherits all of `Q`. Every position of `C` has one parent:

```{code-cell}
:tags: [hide-input]

import matplotlib.pyplot as plt
import numpy as np

import giglib as gigl
from giglib.tools import viz

tables = gigl.Tables()
P = tables.nodes.add_row(1)
Q = tables.nodes.add_row(1)
C = tables.nodes.add_row(0)
D = tables.nodes.add_row(0)
tables.iedges.add_row(C, P, child_left=0, child_right=30, parent_left=0, parent_right=30)
tables.iedges.add_row(C, Q, child_left=30, child_right=60, parent_left=30, parent_right=60)
tables.iedges.add_row(C, P, child_left=60, child_right=100, parent_left=60, parent_right=100)
tables.iedges.add_row(D, Q, child_left=0, child_right=100, parent_left=0, parent_right=100)
tables.validate()

names = {P: "P", Q: "Q", C: "C", D: "D"}
colours = viz.founder_colours([P, Q])
# Each genome coloured by the parent each part comes from (P and Q in their own colours)
features = {
    P: {"from P": ([0], [100], colours[P])},
    Q: {"from Q": ([0], [100], colours[Q])},
    C: {"from P": ([0, 60], [30, 100], colours[P]), "from Q": ([30], [60], colours[Q])},
    D: {"from Q": ([0], [100], colours[Q])},
}
viz.plot_inheritance(tables.copy().graph(), [[P, Q], [C, D]], features=features, labels=names, legend=False)
plt.show()
```

The iedges are added child by child, so the rows of each child are adjacent, and ordered by
chromosome and then by `child_left`:

```{code-cell}
:tags: [hide-input]

print("row  child  parent  child_left  child_right")
for i, ie in enumerate(tables.iedges):
    print(f"{i:>3}  {names[ie.child]:>5}  {names[ie.parent]:>6}  {ie.child_left:>10}  {ie.child_right:>11}")
```

The index maps each child, and each of its chromosomes, to the range of its rows (from its first
row to one past its last), so the rows above `C` are found without searching the table:

```{code-cell}
index = tables.iedges._id_range_for_child  # {child: {chromosome: [start, end]}}
print({names[child]: ranges for child, ranges in index.items()})
```

To find the parent of `C` at position 45, a binary search of the `child_left` values of `C`'s rows
(0, 30 and 60) finds the last iedge that starts at or before 45 (here, row 1). As the iedges of a
child don't overlap, only that one can contain 45, so it does if 45 is before its `child_right`;
if not, the position is in a gap between iedges, and has no parent (e.g. new material, or a root).
This is what {meth}`~giglib.tables.IEdgeTable.id_for_child_at` does:

```{code-cell}
start, end = tables.iedges._id_range_for_child[C][0]
lefts = tables.iedges.child_left[start:end]
row = start + np.searchsorted(lefts, 45, side="right") - 1  # binary search
print("row", row, "contains 45:", tables.iedges.child_left[row] <= 45 < tables.iedges.child_right[row])
print("id_for_child_at:", tables.iedges.id_for_child_at(C, 45))
```

The search halves the candidate rows at each step, so takes about log<sub>2</sub>(*k*) comparisons
for a node with *k* iedges on the chromosome. In a forward simulation, *k* is small for most nodes
(one more than the number of crossovers and rearrangements at the node's birth), so this hardly
matters; it matters for nodes with many iedges, e.g. ancestors after simplification, or nodes
converted from a tree sequence. An interpolation search (guessing the row from the position, as a
fraction of the child's length) could take fewer steps where breakpoints are evenly spread, but
more where they are not, and wouldn't be worth its complexity for small *k*.

A lineage ({meth}`~giglib.Tables.lineage`) repeats this step from each node to its parent until a
position has no parent, so its cost is the number of ancestors it passes through, times the cost of
a step, however long the genomes. {meth}`~giglib.Tables.find_homology` instead traces whole
intervals, reading all the rows above each node it reaches (with
{meth}`~giglib.tables.IEdgeTable.ids_for_child`), so needs the index but not the binary search.

## Keeping the index up to date

Adding a row ({meth}`~giglib.tables.IEdgeTable.add_row`) updates the index in constant time: the
first row of a child and chromosome sets its range to that row alone, and each later row moves the
end of the range to just after it. So the range always runs from the first row of the child (on
that chromosome) to its last. It only lists exactly the child's rows if they are adjacent (with no
rows of other children between them), and only lists them in order of position if they were added
in that order. These are requirements recorded by the validity flags
({data}`~giglib.ValidFlags.IEDGES_FOR_CHILD_ADJACENT`, and the order by chromosome and then by
`child_left`), so the index itself never needs checking: methods that use it require the flags
instead. Nothing about the index depends on node times, so it doesn't need the iedges to be ordered
by child time.

Operations that reorder or remove rows ({meth}`~giglib.Tables.sort`,
{meth}`~giglib.tables.IEdgeTable.squash`, {meth}`~giglib.Tables.simplify`,
{meth}`~giglib.tables.IEdgeTable.clear`) rebuild the index from their output, and those that
renumber nodes ({meth}`~giglib.Tables.remove_non_ancestral_nodes`) renumber its keys. Existing rows
can't otherwise be edited (the columns are read-only), so the index can't become stale.

## Validated rows and the index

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

Tracing also needs parents to be older than their children (so that a path can't loop, and node IDs
are valid). This depends on the node times, so is tied to a version of the node table, and checked
again if the node table changes (see {ref}`sec_validation_incremental`).

## Why this suits forward simulation

In a forward simulation, a child's iedges are known when it is born, as soon as its parents'
crossovers and rearrangements are chosen, and are added together, in order of chromosome and then
of position along the child (as a simulator naturally builds them; adding them together keeps them
adjacent, but doesn't by itself put them in order). Children are born in order, so the table is built
by appending, and is in the canonical order (each child's iedges adjacent and ordered, and children
from oldest to youngest) by construction. Validation, which checks this, then costs time
proportional to the number of new rows, the index costs constant time per row, and the table never
needs sorting, which would take time growing with its whole size, as well as rebuilding the index.

In a backward (coalescent) simulation, a node's iedges are found piecemeal, as its lineages
coalesce at different times, interleaved with those of other nodes, so they aren't adjacent and the
tables would need sorting before tracing. That is how tree sequences are built by _msprime_, and how
_giglib_ converts them ({meth}`~giglib.Tables.from_tree_sequence` sorts once), but it is not a good
fit for algorithms that trace up the graph while it is being built. So _giglib_ is aimed mainly at
forward simulation (where structural variants arise naturally, as events at births), unlike
_tskit_, which serves both.

There is no equivalent index of the iedges *below* a node on tables: tracing down (e.g. to find a
node's descendants) needs a {class}`~giglib.Graph`, which builds one when it is created, as it is
needed less often during a simulation.

## Open questions

- {data}`~giglib.ValidFlags.IEDGES_FOR_TRACING` (needed by `find_homology()` and `simplify()`)
  includes the iedges of each child being adjacent and ordered by chromosome, but not by
  `child_left`, nor non-overlapping, which {meth}`~giglib.Tables.lineage` also requires for its
  binary search. Should the combination include them, so that all tracing has the same
  requirements? (Every valid GIG has them, so this would only affect tables used before full
  validation.)
- The index is a Python dict of dicts of two-item lists, which costs a few hundred bytes per child.
  At chromosome scale (e.g. 10,000 diploids over many generations, before simplification) this may
  matter. As children are added in order of node ID in a forward simulation, a compiled core could
  use an array of offsets instead (see {ref}`sec_design_storage`).
