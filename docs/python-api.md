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

:::{currentmodule} giglib
:::

(sec_python_api)=

# Python API

This page provides formal documentation for the {ref}`giglib<sec_welcome>` Python API.

## Helper classes

```{eval-rst}
.. autoclass:: giglib.Segment
  :members:

.. autoclass:: giglib.Locus
  :members:

.. autoclass:: giglib.NodePosition

.. autoclass:: giglib.PositionMap
  :members: from_intervals, from_iedge, is_reversing, interval, position, inverse, then

.. autoclass:: giglib.Homology
  :members: map, length, is_reversed

.. autoclass:: giglib.LineageStep
  :members: node_position

.. autoclass:: giglib.Descent

.. autoclass:: giglib.LocalTree
  :members: root, parent, children, time, sign, samples, nodes, to_tree_sequence

.. autoclass:: giglib.TskitNameWarning

.. py:data:: UNKNOWN_TIME
    :module: giglib

    The value used for an unknown mutation time (identical to
    :data:`tskit:tskit.UNKNOWN_TIME`). As this is a NaN, test for it using
    :func:`giglib.is_unknown_time`, not ``==``.

.. autofunction:: giglib.is_unknown_time

.. py:data:: NODE_HAS_RECOMBINATION_RATE
    :module: giglib

    The node flag (bit 10, 1024) of a *map node*, whose metadata can have a recombination
    map, which its descendants inherit, and which is found by tracing a position up to the
    nearest map node with a map; a map node with no map marks a node where lineages end,
    which gives them a default rate (see :ref:`sec_design_recombination_map_nodes`). The tools use it to
    place crossovers (see :class:`giglib.tools.recombination.RecombinationRates`).

.. py:data:: MUTATION_IS_MARK
    :module: giglib

    The mutation flag (bit 10, 1024) of a *mark*: a mutation row with an empty derived state,
    which changes no base, but is otherwise inherited, moved and removed like other mutations
    (see :ref:`sec_design_mutations_marks`).
```

(sec_python_api_files)=

## Saving and loading

See {ref}`sec_usage_saving` (experimental). GIGs and tables are saved by {meth}`Graph.dump`
and {meth}`Tables.dump`, and tables are loaded by {meth}`Tables.load`.

```{eval-rst}
.. autofunction:: giglib.load

.. autoclass:: giglib.FileFormatError
```

### Provenance

Provenance records (see {ref}`sec_usage_provenance`) are made by:

```{eval-rst}
.. autofunction:: giglib.provenance.make_record

.. autofunction:: giglib.provenance.jsonable
```

(sec_python_api_intervals)=

## Interval sets

```{eval-rst}
.. automodule:: giglib.intervals
  :members: normalise, contains, overlapping, union, add, intersect, subtract, coverage, covered_more_than_once, pieces

.. currentmodule:: giglib
```


## The **Tables** class

:::{note}
Some `Tables` methods require the data stored in the tables
(in particular that in the {class}`tables.IEdgeTable`) to
conform to certain validity conditions before running. See
{ref}`sec_python_api_tables_validity`.
:::

```{eval-rst}
.. autoclass:: giglib.Tables
  :members:
```

(sec_python_api_tables_validity)=

### Validity flags for **Tables**

:::{seealso}
{ref}`sec_validation` explains the validity flags, and how to check them. The requirements
for a GIG are also listed in {meth}`Tables.graph`.
:::

```{eval-rst}
.. autoclass:: ValidityFlags
  :members:
```

## Specific tables

### The **IEdgeTable** class

```{eval-rst}
.. autoclass:: giglib.tables.IEdgeTable
  :members:
  :inherited-members: BaseTable, BaseExtraTable, object
```

### The **NodeTable** class

```{eval-rst}
.. autoclass:: giglib.tables.NodeTable
  :members:
```

### The **IndividualTable** class

```{eval-rst}
.. autoclass:: giglib.tables.IndividualTable
  :members:
```

### The **MutationTable** class

```{eval-rst}
.. autoclass:: giglib.tables.MutationTable
  :members:
  :inherited-members: BaseTable, BaseExtraTable, object
```

### The **ProvenanceTable** class

```{eval-rst}
.. autoclass:: giglib.tables.ProvenanceTable
  :members:
```

### Table rows

```{eval-rst}
.. autoclass:: giglib.tables.IEdgeTableRow
  :members:
  :inherited-members: tuple

.. autoclass:: giglib.tables.NodeTableRow
  :members:
  :inherited-members: tuple

.. autoclass:: giglib.tables.IndividualTableRow
  :members:
  :inherited-members: tuple

.. autoclass:: giglib.tables.MutationTableRow
  :members:
  :inherited-members: tuple

.. autoclass:: giglib.tables.ProvenanceTableRow
  :members:
  :inherited-members: tuple
```

## The **Graph** class

```{eval-rst}
.. autoclass:: giglib.Graph
  :members:
```

### Graph objects

Accessors on a {class}`Graph` return objects rather than IDs. Collections of these
objects are returned as a sequence-like view, which supports ``len()``, indexing,
and iteration.

```{eval-rst}
.. autoclass:: giglib.graph.Node
  :members:
  :inherited-members: tuple

.. autoclass:: giglib.graph.IEdge
  :members:
  :inherited-members: tuple

.. autoclass:: giglib.graph.Individual
  :members:
  :inherited-members: tuple

.. autoclass:: giglib.graph.Mutation
  :members:
  :inherited-members: tuple

.. autoclass:: giglib.graph.Provenance
  :members:
  :inherited-members: tuple

.. autoclass:: giglib.graph.GIGItemIterator
```
