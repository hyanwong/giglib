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

(sec_validation)=

# Validation

_giglib_ checks the validity of a GIG differently from _tskit_. This page explains why, what is
checked, and how to choose between the ways of checking.

## The idea

In _tskit_, a set of tables is either a valid tree sequence or not. Validity is checked all at
once, when the tables are turned into a tree sequence (`tables.tree_sequence()`), and algorithms
generally run on the tree sequence, not on the tables.

_giglib_ instead allows algorithms to run directly on a set of {class}`~giglib.Tables`, e.g. while
a forward simulation is adding rows to them, without the cost of repeatedly freezing them into a
{class}`~giglib.Graph`. The main reason is the need to **locate homologous positions during a
forward simulation**. With no shared coordinate system, choosing a recombination breakpoint means
finding equivalent positions in the two parental genomes, by tracing them up the graph (e.g. with
{meth}`~giglib.Tables.find_homology`) every time a child is created. In a tree sequence this
problem doesn't arise, as every genome uses the same coordinates. Simulations also need to
simplify their tables regularly, without turning them into a `Graph` (just as _tskit_'s
{meth}`tskit:tskit.TableCollection.simplify` works on tables, not tree sequences). But
algorithms on tables can only give correct answers if the tables satisfy certain properties, such
as parents being older than their children.

So _giglib_ tracks validity as a set of **separate guarantees**, each recorded by a flag (see
{class}`~giglib.ValidityFlags`), rather than as a single yes or no. Each guarantee is an
**invariant** of the tables: a property that must keep holding as rows are added, if algorithms
that rely on it are to keep giving correct answers.

- **Each algorithm checks for just the guarantees it needs,** and refuses to run without them.
  For example, {meth}`~giglib.Tables.find_homology` needs what is required to trace intervals
  up through the iedges ({data}`~giglib.ValidityFlags.IEDGES_FOR_TRACING`: parents older than their
  children, valid intervals, and the iedges for each child adjacent and ordered by chromosome),
  but not e.g. the full canonical sort order.
- **A {class}`~giglib.Graph` requires all the guarantees** ({data}`~giglib.ValidityFlags.GIG`).
  Creating one checks any guarantees that are not already flagged, and then freezes the tables.
- **Guarantees are checked with {meth}`~giglib.Tables.validate`,** which only checks the rows
  added since it was last called, so it is cheap to call often (see
  {ref}`sec_validation_incremental`). Adding rows makes no checks (apart from refusing
  non-integer values).

The flags concern the iedges and the mutations tables, as that is where the important guarantees
are (see {ref}`sec_validation_other` for the other checks).

## The flags

Each flag records one guarantee about the iedges table:

| Flag | Guarantees | Needs node times? |
|---|---|---|
| `IEDGES_INTEGERS` | Coordinates and chromosome IDs are non-negative. (All values are integers, as adding a row refuses others. The edge ID may be `NULL`.) | |
| `IEDGES_INTERVALS` | Each iedge's child and parent intervals have the same length | |
| `IEDGES_CHILD_INTERVAL_POSITIVE` | `child_left < child_right` (only parent intervals can be reversed, for inversions) | |
| `IEDGES_FOR_CHILD_NONOVERLAPPING` | Each position of a child's chromosome has at most one parent | |
| `IEDGES_PARENT_OLDER_THAN_CHILD` | Every parent is older than its child (so the graph is acyclic), and both are nodes in the node table (i.e. the node IDs are valid) | yes |
| `IEDGES_SAME_CHILD_PARENT_FOR_EDGE` | iedges with the same edge ID have the same child and parent | |
| `IEDGES_FOR_CHILD_ADJACENT` | The iedges for each child are next to each other in the table | |
| `IEDGES_FOR_CHILD_PRIMARY_ORDER_CHR_ASC` | ... and ordered by chromosome | |
| `IEDGES_FOR_CHILD_SECONDARY_ORDER_LEFT_ASC` | ... and then by `child_left` | |
| `IEDGES_PRIMARY_ORDER_CHILD_TIME_DESC` | Children are ordered from oldest to youngest | yes |
| `IEDGES_SECONDARY_ORDER_CHILD_ID_ASC` | ... and children of equal time by ID | yes |

The first five define what a GIG *is*. The others define a canonical order of the iedges, which
algorithms rely on for efficiency: e.g. with the iedges above each node adjacent, and ordered by
`child_left`, the iedge above a node at a position is found by binary search, as each position has at
most one parent (see {ref}`sec_design_tracing`).

And each of these records one guarantee about the mutations table ({issue}`182`):

| Flag | Guarantees | Needs node times? |
|---|---|---|
| `MUTATIONS_NODE_TIMES` | Each mutation's node exists, and a known time is finite and at least the time of its node | yes |
| `MUTATIONS_PARENT_TIMES` | A known time is younger than the parent of its node at its position, if any (so it also needs the iedges) | yes |
| `MUTATIONS_TIME_ORDERED` | Among the mutations at the same node, chromosome and position (a "stack"), those with known times are oldest first in table order, which says which came first | |
| `MUTATIONS_POSITIONS` | Positions and chromosome IDs are non-negative | |
| `MUTATIONS_FOR_NODE_ADJACENT` | The mutations above each node are next to each other in the table | |
| `MUTATIONS_FOR_NODE_ORDER_CHR_ASC` | ... and ordered by chromosome | |
| `MUTATIONS_FOR_NODE_ORDER_POS_ASC` | ... and then by position | |

The last three ({data}`~giglib.ValidityFlags.MUTATIONS_WITHIN_NODE_SORTED`), needed to find the
mutations above a node (e.g. to decode alleles), are always up to date: the index of the mutations
above each node records them as rows are added. There is no requirement on the order of the nodes
in the mutations table.

Some useful combinations are also defined, such as:

- {data}`~giglib.ValidityFlags.GIG` (`IEDGES_ALL | MUTATIONS_ALL`): everything, as needed to create
  a `Graph`.
- {data}`~giglib.ValidityFlags.IEDGES_WITHIN_CHILD_SORTED`: the iedges for each child are adjacent,
  and ordered by chromosome and then position. Needed e.g. by
  {meth}`~giglib.tables.IEdgeTable.squash`.
- {data}`~giglib.ValidityFlags.IEDGES_SORTED`: the full canonical order, as produced by
  {meth}`~giglib.Tables.sort`.
- {data}`~giglib.ValidityFlags.IEDGES_FOR_TRACING`: what is needed to trace intervals up through
  the iedges of a set of tables (parents older than children, valid intervals, and the iedges for
  each child adjacent and ordered by chromosome).
- {data}`~giglib.ValidityFlags.IEDGES_COMBO_NODE_TABLE`: the flags that need the node table.

Some examples of what methods require:

| Method | Requires |
|---|---|
| `tables.iedges.ids_for_child()` | `IEDGES_FOR_CHILD_ADJACENT`, `IEDGES_FOR_CHILD_PRIMARY_ORDER_CHR_ASC` |
| `tables.find_homology()` | `IEDGES_FOR_TRACING` |
| `tables.trim_to_ancestry()` | `IEDGES_FOR_TRACING` |
| `tables.keep_intervals()` | `IEDGES_FOR_TRACING` |
| `tables.simplify()` | `IEDGES_FOR_TRACING` |
| `tables.iedges.squash()` | `IEDGES_WITHIN_CHILD_SORTED` |
| `tables.graph()` | `GIG` (everything) |

## How flags are set and unset

```{code-cell}
import giglib as gigl
from giglib import ValidityFlags

tables = gigl.Tables()
parent = tables.nodes.add_row(1)
child = tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
print(tables.iedges.validity_flags == ValidityFlags.IEDGES_ALL)  # an empty table satisfies everything
```

**Adding a row** makes no checks (apart from refusing non-integer values), so the table can no
longer guarantee anything, and the iedge flags are removed:

```{code-cell}
tables.iedges.add_row(child, parent, child_right=100)
print(tables.iedges.validity_flags == 0)
```

**Validating** with {meth}`~giglib.Tables.validate` checks the requested guarantees (by default,
all of them), setting the flag of each, and raising an error for the first that doesn't hold:

```{code-cell}
tables.validate()
print(tables.iedges.validity_flags == ValidityFlags.IEDGES_ALL)

tables.iedges.add_row(child, parent, child_left=50, child_right=150)  # overlaps the first
try:
    tables.validate()
except ValueError as e:
    print("Error:", e)
```

Requirements that have already been validated are only checked for the rows added since then
(see {ref}`sec_validation_incremental`), so validating after adding a few rows is usually cheap,
however large the tables are. Requirements that haven't been validated before, and those that
depend on node times after the node table has changed, are checked for all the rows.

Other ways that flags are set:

- {meth}`~giglib.Tables.sort` sorts the iedges, and sets the ordering flags.
- {meth}`~giglib.Tables.from_tree_sequence` sets the flags guaranteed by a valid tree sequence
  ({data}`~giglib.ValidityFlags.IEDGES_FROM_TSKIT`).
- {meth}`~giglib.tables.IEdgeTable.set_bitflag` sets flags for the whole table *without checking
  anything*. It is a promise, which algorithms then trust (see below).
  {meth}`~giglib.tables.IEdgeTable.unset_bitflag` removes flags.

Algorithms refuse to run if the flags they need are missing, even if the tables happen to be
valid, and the error names the missing flags:

```{code-cell}
tables.iedges.clear()
tables.iedges.add_row(child, parent, child_right=100)
other_child = tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
tables.iedges.add_row(other_child, parent, child_right=300)  # flags removed
try:
    tables.find_homology(child, other_child)
except ValueError as e:
    print("Error:", e)
```

Validating just what the algorithm needs is enough:

```{code-cell}
tables.validate(ValidityFlags.IEDGES_FOR_TRACING)
homology = tables.find_homology(child, other_child)
print("MRCA nodes:", [h.mrca for h in homology])
```

(sec_validation_incremental)=

## Why only new rows need checking

Validation is incremental: the tables record how many iedges have been checked (the
{ref}`validated rows<sec_validation_validated_rows>`), and for which requirements. When
{meth}`~giglib.Tables.validate` is next called, a requirement that already held for the validated
rows is only checked for the new rows; one that wasn't known to hold is checked for all the rows.

This is enough because adding rows only *appends* to the table: existing rows don't move or
change. Adding a row can certainly make the table invalid (e.g. a new iedge whose child is older
than the previous iedge's child means the iedges are no longer ordered by child time), but **any
new violation must involve a new row**, so only the new rows need checking. That's true of each
kind of requirement:

- **Requirements about a single iedge** (integer coordinates, equal spans,
  `child_left < child_right`, the parent being older than the child): an existing iedge doesn't
  change, so still satisfies them.
- **Requirements comparing each iedge with the previous one** (the ordering requirements, e.g.
  children ordered by time, or each child's iedges by chromosome and position): pairs of existing
  iedges are unchanged, so the only pairs to check are the last existing iedge with the first new
  one, and pairs of new iedges.
- **Requirements over a group of iedges:** the iedges of a child must be adjacent, and must not
  overlap, and iedges with the same edge ID must have the same child and parent. A new violation
  needs a new iedge in the group, so only groups containing new iedges are checked (using the
  index of the iedges for each child, or the edge IDs of the new iedges).

Operations that reorder or change existing iedges, such as {meth}`~giglib.Tables.sort`,
{meth}`~giglib.tables.IEdgeTable.squash` or {meth}`~giglib.tables.IEdgeTable.clear`, set the
flags that they guarantee for all the rows.

**Mutations** are validated in the same way, with one difference: as well as the node times,
`MUTATIONS_PARENT_TIMES` depends on the *iedges*, as adding an iedge can give an existing
mutation a younger parent. So the mutations record which iedges they were checked against, and if
iedges have been added, or the iedge table replaced, since then, that requirement is checked again
for all the mutations (by bisection of the iedges above each node, about 2 µs per mutation).

**Adding nodes** doesn't break any requirement either: it doesn't change the times of existing
nodes, or which node an existing ID refers to, and the node table has no order of its own. But
the node table *can* be changed in other ways, e.g. by being cleared and refilled, by replacing
a row whose time changes (`tables.nodes[u] = tables.nodes[u]._replace(time=...)`), or by
{meth}`~giglib.Tables.change_times`. So the node table records whenever its existing rows
change, and the requirements that depend on node times are then checked again for all the iedges.
Algorithms that rely on these flags (e.g. {meth}`~giglib.Tables.find_homology`) check them
again in the same way.

The cost of {meth}`~giglib.Tables.validate` is therefore usually proportional to the number of
new rows, plus a fixed cost of about 50 µs per call. The exceptions are the group requirements,
which can read earlier rows: iedges with the same (non-`NULL`) edge ID as new ones, and the
earlier iedges of a new iedge's child, if the iedges of each child aren't also being checked to
be sorted (when they are, each new iedge only needs comparing with the previous one). Checking costs about 0.5 µs per iedge when many rows are
checked at once (e.g. when creating a `Graph` from tables built without validation).

(sec_validation_validated_rows)=

## Validated rows

The **validated rows** are the first rows of the iedges table, which were checked when
{meth}`~giglib.Tables.validate` was last called (their number is
{attr}`tables.iedges.num_validated<giglib.tables.IEdgeTable.num_validated>`). Rows added since then
are not validated, so the flags of the whole table ({attr}`~giglib.tables.IEdgeTable.validity_flags`) are
removed until they are. But the flags still hold for the validated rows, and methods that only read
the iedges of particular nodes can use them:

- {meth}`~giglib.tables.IEdgeTable.ids_for_child`, {meth}`~giglib.tables.IEdgeTable.max_pos_as_child`
  and {meth}`~giglib.tables.IEdgeTable.min_pos_as_child` run if all the iedges of the node are
  validated rows.
- {meth}`~giglib.Tables.find_homology` runs if the iedges of every node that it traces through
  are validated rows. Its error names the first node whose iedges are not.

Methods that use the whole table (e.g. {meth}`~giglib.Tables.trim_to_ancestry`, or creating a
`Graph`) still need all the rows to be validated.

This is safe even if a later row adds to the iedges of a node whose earlier iedges were validated:
the index of the iedges for each child records the last row of each node, so the method then
refuses to read that node's iedges. If the node table has changed since the requirements that
depend on node times were checked, they are checked again for the validated rows only, so
unvalidated rows cause no errors until they are validated.

```{code-cell}
tables = gigl.Tables()
root = tables.nodes.add_row(2)
mum = tables.nodes.add_row(1)
dad = tables.nodes.add_row(1)
tables.iedges.add_row(mum, root, child_right=100)
tables.iedges.add_row(dad, root, child_right=100)
tables.validate()
kid = tables.nodes.add_row(0)
tables.iedges.add_row(kid, mum, child_right=50)  # not yet validated
print(tables.iedges.num_validated, "of", len(tables.iedges), "rows validated")
print("MRCA of mum and dad:", [h.mrca for h in tables.find_homology(mum, dad)])
try:
    tables.find_homology(kid, dad)
except ValueError as e:
    print("Error:", e)
```

(sec_validation_choosing)=

## Choosing how to validate

There are two approaches:

1. **Add rows, then validate** with {meth}`~giglib.Tables.validate` before running an algorithm
   that needs the flags. This catches any mistakes, and as only the new rows are checked, can be
   done as often as needed: e.g. once all of a child's iedges have been added, or after each row
   (to find out exactly which row breaks a requirement, when writing or debugging code).
2. **Skip the checks** with {meth}`~giglib.tables.IEdgeTable.set_bitflag`. The flags are set
   without any checking, so this avoids the cost of validating, but it is only safe if the code
   adding the rows is known to be correct. If that code later changes, and breaks a guarantee,
   nothing will notice: algorithms that trust the flags may quietly give wrong answers.

Creating a `Graph` uses approach 1, so is cheap for tables that are already validated (e.g.
converted from a tree sequence).

### Forward simulations

In a forward simulation, adding rows and running algorithms alternate. For each child,
homologous positions in its parents are located (e.g. with
{meth}`~giglib.Tables.find_homology`) to choose recombination breakpoints, and then the
child's iedges are added.

Locating homologous positions only reads *older* material: the ancestry of the parents, whose
iedges were added in earlier generations. So it is enough to validate once per generation (e.g.
before adding the next generation): the parents' iedges are then
{ref}`validated rows<sec_validation_validated_rows>`, and the iedges of the children being added
don't need to be. This only checks each iedge once, and the fixed cost is only paid once per
generation.

### Other algorithms on tables

Simulations also run other algorithms on their tables, e.g. regular simplification. What these
need, and the flags they leave on their output:

| Method | Requires | Leaves |
|---|---|---|
| {meth}`~giglib.Tables.simplify` (and {meth}`~giglib.Tables.trim_to_ancestry`) | `IEDGES_FOR_TRACING` | all the flags (it builds new tables, and validates them) |
| {meth}`~giglib.Tables.decapitate` | none, unless there are mutations to keep (with the default `discard_old_mutations=False`), when the tables must form a valid GIG | the input's order-independent flags, plus the ordering flags |
| {meth}`~giglib.Tables.keep_intervals` | `IEDGES_FOR_TRACING` | the input's order-independent flags, plus the ordering flags |
| {meth}`~giglib.Tables.trim` | (none) | the input's order-independent flags, plus the ordering flags |
| {meth}`~giglib.Tables.remove_non_ancestral_nodes` | `IEDGES_PARENT_OLDER_THAN_CHILD` (so that node IDs are valid) | all the flags |
| {meth}`~giglib.Tables.sort` | (none) | adds the ordering flags |

The "order-independent" flags ({data}`~giglib.ValidityFlags.IEDGES_ORDER_INDEPENDENT`) are the
guarantees that still hold if iedges are removed or reordered, or trimmed to part of their
interval (at integer positions, with the child and parent intervals trimmed to corresponding
positions), with node times unchanged. An example is that parents are older than children.
`decapitate()` and `keep_intervals()` build their output from the input iedges in this way, so
they keep any of these flags that the input had ({issue}`181`). `trim()` shifts the coordinates
of each genome, by the same amount in every iedge above or below it, which keeps them too. Those
that depend on node times
are rechecked first if the node table has changed since they were checked.

`simplify()` also keeps the mutation flags, as its output is valid by construction: it moves a
mutation down to a descendant node, below the same parent or an older one, and with
`iedges_only=True` (as in `trim_to_ancestry()`) it leaves the mutations unchanged, and removing
iedges can't give a mutation a younger parent. So a `Graph` made from its output needn't check
the mutations again.

So, given valid tables, these methods give valid tables, and algorithms such as
{meth}`~giglib.Tables.find_homology` can be run straight after simplifying, without
validating again.

Locating homologous positions efficiently is also the purpose of the "homology index" (deferred:
{issue}`140`; see {ref}`sec_design_homology_index`), which would need the same guarantees.

(sec_validation_other)=

## Other checks

One property has no flag, and is always checked when creating a `Graph`: multi-character alleles
that cannot be complemented are flagged with a warning, if the GIG has inversions (see
{ref}`sec_design_mutations`).

(sec_validation_improvements)=

## Possible improvements

- **Keeping flags through future table algorithms:** like `decapitate()`, simplification could
  keep the flags that its output satisfies by construction, rather than validating it.
- **Rechecking fewer mutations when iedges are added:** only those above the children of the new
  iedges can be given a younger parent, which the index of mutations by node could find, rather
  than checking all the mutations again.
- **More flags:** perhaps an optional flag for code that never creates insertions, requiring the
  iedges of each child to cover its chromosomes without gaps (inserted material is allowed to have
  no parent: see {ref}`sec_design_insertions`).
