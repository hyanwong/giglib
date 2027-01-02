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

(sec_glossary)=

# Glossary

Short definitions of the terms used in these docs, each with a link to where it is explained
more fully. Some are used differently from _tskit_ or from genome browsers, because genomes in a
GIG don't share a coordinate system.

```{glossary}
activity site
  The first base of a copy of a transposable element, which stands for the copy as a whole: e.g.
  a silenced or dead copy is marked there (see
  {ref}`sec_tools_simulation_transposable_elements_marks`).

all-coalescent, part-coalescent, non-coalescent
  Of an ancestral node: whether it is a {term}`branch point` at all, some or none of the positions
  of its genome that the samples inherit. {meth}`~giglib.Tables.simplify` removes non-coalescent
  nodes, and keeps a part-coalescent node only where it is a branch point (see
  {ref}`sec_design_simplification_branch_points`). "Unary" is avoided for these, as a node can be
  part-coalescent.

anchor
  A node (usually at time +inf) whose metadata records features of its genome, e.g. the element of
  a family of transposable elements at its {term}`node of origin`, so that their copies can be
  found by tracing down from it (see {ref}`sec_tools_annotations`).

branch point
  A position of an ancestral genome where lineages of sample positions merge (a node of a
  {term}`local tree` with two or more children): either from
  different children (a split) or through two iedges of the same child (a copy, e.g. the parent of
  a duplication). Simplification keeps exactly the branch points (see
  {ref}`sec_design_simplification_branch_points`).

chromosome
  One of the separate sequences of a genome, identified by an integer ID (default 0). Each has its
  own coordinates, starting at 0, and an iedge can connect different chromosomes of a child and a
  parent.

competent copy
  A copy of a transposable element that can still transpose: whole, and not mutated or silenced
  (see {ref}`sec_tools_simulation_transposable_elements`).

default homology root
  The node at time +inf from which a simulation's founders inherit their genomes, so that they are
  homologous (see {ref}`sec_tools_simulation`).

GIG
  A genetic inheritance graph: like a _tskit_ tree sequence, a record of how genomes inherit from
  their parents, but in which each {term}`iedge` records the inherited interval in both the child's
  and the parent's coordinates, so genomes can rearrange (see {ref}`sec_concepts`).

homology
  Homology by descent: two positions are homologous if they trace back, through the iedges, to the
  same position of a common ancestor. It is recorded in the graph, not inferred from similarity of
  sequence (see {ref}`sec_concepts_homology`).

iedge
  An interval-edge: a row of the iedges table, recording that an interval of a child's genome
  is inherited from an interval of the same length of a parent's genome, possibly on another
  chromosome, at other positions, or inverted (see {ref}`sec_concepts`).

lineage
  The path of a single position of a genome back through its ancestors, one parent position at a
  time, to a node where it has no parent (see {meth}`~giglib.Tables.lineage`).

local tree
  The genealogy of one ancestral position: its root is that position, its tips are the copies of
  it in the samples, and its other nodes are the positions that their lineages pass through. Its
  nodes are positions of genomes (each a {class}`~giglib.NodePosition`), not whole genomes, so a
  genome with two copies of the position (e.g. after a duplication) has two tips. A tree
  sequence's local trees are the special case in which every genome has each position once, at
  the same coordinate (see {ref}`sec_concepts_local_trees` and {meth}`~giglib.Graph.tree_below`).

location
  In _giglib_, as in _tskit_, the spatial location of an individual (a column of the individuals
  table). Not to be confused with a {term}`locus`.

locus
  A position on a chromosome, in the coordinates of a particular node: a
  {class}`~giglib.Locus` `(position, chromosome)`. Unlike a locus in reference coordinates, it is
  not shared by all genomes: the homologous positions of other genomes are found through the
  iedges.

mark
  A mutation that changes no base, recording an event at a position (e.g. the silencing or death of
  a copy of a transposable element) so that simplification moves it with the position (see
  {ref}`sec_design_mutations_marks`).

metadata
  Data that a program stores with a row of the node, individual or mutation tables (e.g. the
  features recorded by an {term}`anchor`), or with the tables as a whole (top-level metadata,
  `tables.metadata`, e.g. a simulator's settings). It can be any Python object that can be copied
  and compared. Unlike {term}`provenance`, which records how the tables were made, metadata is
  information about what they contain (see {ref}`sec_usage_tskit_differences`).

MRCA
  The most recent common ancestor of two homologous positions: the node where their lineages
  first meet.

node
  A genome: a haploid set of chromosomes, at a time, as in _tskit_. Ancestral nodes may record
  only the parts of their genomes that are inherited.

node of origin
  The {term}`anchor` of a family of transposable elements, whose genome is the family's element,
  so that all its copies descend from it.

provenance
  A record of how the tables were made: a row of the provenance table for each operation
  recorded (a conversion, a simplification or a run of a simulator), with a timestamp and the
  operation's parameters, as in _tskit_. It describes the history of the data rather than being
  part of it, and records what it can rather than everything (see {ref}`sec_usage_provenance`).

resurrectable
  Of dead copies of a transposable element: able to become competent again, by recombination
  between copies broken in different places, as in the first TE simulator; in the second, they
  aren't (see {ref}`sec_tools_simulation_transposable_elements`).

sample
  A node flagged as a sample, whose ancestry is of interest: e.g. simplification keeps the
  ancestry of the samples, and nothing else.

segment
  An interval of a chromosome, from `left` (inclusive) to `right` (exclusive): a
  {class}`~giglib.Segment` `(left, right, chromosome)`.

validity flags
  The separate requirements that tables can meet (e.g. that iedges are sorted, or that no position
  of a child has two parents), tracked individually rather than as a single valid or invalid, so
  that each algorithm checks only what it needs (see {ref}`sec_validation`).
```
