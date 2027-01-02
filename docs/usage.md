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

(sec_usage)=

# Usage

The fundamental data structures and API provided by _giglib_
intentionally mirror that of [tskit](https://tskit.dev/learn/) (which makes it easy e.g. to initialise a GIG
from an msprime-simulated tree sequence 🎉). Nevertheless, there are a number of terminological
and implementation differences, an incomplete list of which are below.

(sec_usage_overview)=

## Overview

**Building a GIG.** Create an empty set of tables with `gigl.Tables()`, then add genomes with
`tables.nodes.add_row()` and inheritance with `tables.iedges.add_row()`, which gives the
inherited interval in both the child's and the parent's coordinates, so it can record
inversions, duplications and other rearrangements. Genetic variation is stored with
`tables.mutations.add_row()`, and individuals (e.g. diploids) with
`tables.individuals.add_row()`. Put the tables in order with `tables.sort()`, check them with
`tables.validate()`, then freeze them into a read-only `Graph` with `tables.graph()`. A GIG
with no structural variation can also be made from a _tskit_ tree sequence with
`Graph.from_tree_sequence()`, and converted back with `gig.to_tree_sequence()`. For tree
sequences with indels, see {ref}`sec_tools_indels`.

**Using tables while they grow.** Algorithms can run on the tables as well as on a frozen
graph, as long as the tables meet the validity requirements that the algorithm needs (see
{ref}`sec_validation`). Validation only checks the rows added since it was last called, so a
simulator can keep adding generations and keep using the tables, without freezing them each
time.

**Reading sequences.** `gig.haplotype(u)` gives a genome's sequence,
`gig.allele_at(u, position)` a single allele, and `gig.sequence_length(u)` its length (which
can differ between genomes).

**Tracing through the graph.** `gig.iedges_for_child(u)` and `gig.iedges_for_parent(u)` give
the iedges above and below a genome, and `IEdge.transform_position()` (or a
{class}`~giglib.PositionMap`) maps a position between the child's and the parent's coordinates.

**Homology.** A key task when comparing two chromosomes is to find which of their regions are
homologous, e.g. to place crossovers. `find_homology(u, v)` finds the segments of `u` and `v`
that descend from the same segment of a common ancestor. In a GIG, sequences can be homologous
at different levels (reflecting the fact that e.g. genes within a gene family are homologous to
some degree), and its `mode` says which to find: see {ref}`sec_usage_homology` below.

**Simplifying and trimming.** `simplify()` keeps only what is needed to describe the ancestry of
the samples (the samples, and the nodes where their lineages merge), like _tskit_'s `simplify()`,
without changing their haplotypes or homology (see {ref}`sec_design_simplification`).
`trim_to_ancestry()` only removes the material of the iedges that doesn't reach the samples (or
other nodes, if given), leaving the nodes and mutations unchanged, and
`decapitate()` removes everything older than a given time.
`keep_intervals(node, intervals)` keeps only the material that shares its ancestry with some
intervals of one genome: the intervals are traced up to where their positions have no parent, and
everything that descends from there is kept, in every genome (so every copy of a duplicated region,
in either orientation). As in _tskit_, coordinates are unchanged, and `trim()` then removes the
space at the left of each genome. Unlike in _tskit_, the shift can differ between genomes, as each
has its own coordinates (e.g. a region starts further right in a genome with a longer
microsatellite before it), but genomes joined by iedges that keep their coordinates are shifted
together, so that they stay aligned. (The length of a genome is worked out from its iedges, so
there is nothing to remove at the right.) For example, keeping a region that each genome has once,
on the same chromosome, in the same orientation, with no insertions or deletions within it, and trimming, gives a colinear
GIG that can be converted to a tree sequence.

**Tools.** The experimental {ref}`giglib.tools <sec_tools>` package has extras built on these:
converting tree sequences with indels, finding and plotting homology, and some simple
examples to show how to build targeted simulators.

(sec_usage_homology)=

## Finding homology

Two positions, in genomes `u` and `v`, are **homologous** if they descend from the same position
in a common ancestor. This is homology *by descent*, recorded in the graph, not sequence
similarity: homologous positions can have different bases (if one has mutated), and positions
with the same base need not be homologous. It is a generalisation of *identity by descent*
(IBD), in which the shared segments can be at different positions in the two genomes, or
reversed.

Each position of a genome has a single parent position, so following a position back through
its ancestors gives a single lineage. Two lineages meet at the most recent common ancestor
(MRCA) of the two positions, either where a position was passed to two different children
(**allelic** homology, as for alleles of the same gene in two people), or where a region was
duplicated, so that a single child inherited the position twice (**paralogous** homology, as
between the members of a gene family).

When a genome replicates, its two copies share every position, so two genomes descended from a
common ancestor usually have one long stretch of allelic homology, broken up by any later
duplications, deletions and other rearrangements. But a position can also have *remote*
homology through older ancestors, e.g. with copies of a region that was duplicated long ago. If
every position ultimately descends from a single ancestral position, every pair of positions is
homologous at some level, and what matters is the time of their MRCA (TMRCA).

{meth}`Tables.find_homology() <giglib.Tables.find_homology>` (or {meth}`Graph.find_homology() <giglib.Graph.find_homology>`) finds the
homology between two genomes, as a list of {class}`~giglib.Homology` records. Each gives a
segment of `u`, the homologous segment of `v`, their MRCA, and the segment of the MRCA they
descend from. Its `mode` says which homology to find:

- `"first_mrca"` (the default) stops tracing each lineage at the first MRCA that it reaches.
  This is the least work, and finds the homology usually wanted for placing a crossover. But it
  can miss some homology of a region that has more copies in one genome than the other.
- `"closest_homologues"` finds the closest homologues of every position (in either genome): the
  homologous positions in the other genome with the most recent MRCA. Unlike `"first_mrca"`,
  every position with any homology gets some, but the remote homology through older ancestors
  is left out.
- `"closest_homologues_of_u"` finds the closest homologues of the positions of `u` only. With
  `u_left` and `u_right`, only an interval of `u` is traced, and tracing stops once every
  position in it has found its closest homologues, so this is a cheap way to find the homology of
  a small region (e.g. near a candidate crossover).
- `"all"` finds all the homology, through every common ancestor. This can be much more work
  (and much more homology), which the `time_cutoff` parameter can limit.

If `u` and `v` are the same genome, `find_homology` finds the homology between different
positions of it (paralogous homology, e.g. between the copies of a duplicated region), leaving
out each position's trivial homology with itself.

**The homology of a single position.** `find_homology` traces the whole of `v`, as it can't
know in advance which of its positions are homologous to those of `u`. To find the homology
around a single position of `u` (e.g. a candidate crossover), use
{meth}`Tables.find_homology_block() <giglib.Tables.find_homology_block>` (or
{meth}`Graph.find_homology_block() <giglib.Graph.find_homology_block>`). It returns one
{class}`~giglib.Homology` record: the *block* around the position that reaches its MRCA with its
homologue through the same iedges, so with the same map, found from the spans of their lineages
({meth}`Tables.lineage() <giglib.Tables.lineage>` traces a single position up the graph). Without
a `guess`, the homologue is the position's closest homologue, found with `find_homology`. Given a
`guess` (a position of `v`), it is searched for locally instead, correcting the guess by where its
lineage and the position's meet, which costs about the depth of the graph, however long the
genomes are, but finds *a* homologue along the chain the guess starts on, not necessarily the
closest. See {ref}`sec_design_finding_homology`. With `return_empty_stretch=True` (and a `guess`),
it returns a tuple instead: `(block, None)` if a block is found, or else `(None, stretch)`, where
`stretch` is a {class}`~giglib.Segment` of `u` around the position from which a search, with the
guess moved by the same amount, would find nothing either (e.g. to skip the rest of an insertion
in `u` in one step, as the crossover sampler does). The stretch is safe to skip, as the search
from each of its positions makes the same choices, but needn't include every position nearby from
which nothing would be found.

See {ref}`this example <sec_examples_homology>` for how to use and interpret the records, and
how the modes differ. The experimental {ref}`homology tools <sec_tools_homology>` build on this,
e.g. to join homology into chains, and to plot it. The
{ref}`homology design note <sec_design_homology>` discusses homology in more detail.

(sec_usage_consistency)=

## Conventions

Where there is a conflict, _giglib_ aims for internal consistency rather than
compatibility with _tskit_. In particular:

- **Attributes versus methods** Fixed properties of a GIG are attributes
  (e.g. `gig.nodes`, `gig.iedges`, `gig.time_units`); anything that takes
  parameters or performs a query is a method (e.g. `gig.filter_nodes(flags=..., time=...)`,
  `gig.sample_nodes(time=...)`, `gig.iedges_for_child(u)`).
- **Graphs return objects, tables return IDs** Methods on a `Graph` return objects such as
  `Node` or `IEdge` instances. Collections of objects are returned as sequence-like views
  which support `len()`, indexing and iteration, and whose (read-only) IDs are available via `.ids`,
  e.g. `len(gig.sample_nodes())` or `gig.sample_nodes(time=0).ids`. Methods with the same name
  on a `Tables` object return numpy arrays of IDs instead, e.g. `tables.sample_nodes()`.
- **Same names on both layers** As far as possible, the same query has the same name on `Graph`
  and `Tables` objects, so the object you call it on determines whether you get objects or IDs.
  Queries on a single table are named after what they return, e.g. `gig.iedges_for_child(u)`
  gives `IEdge` objects, and `tables.iedges.ids_for_child(u)` gives iedge IDs.
- **Lenient inputs** Methods on a `Graph` that take a node accept either a node ID or a `Node` object.
- **Nodes first, iedge coordinates by keyword** Methods that add a row take the node(s) first, e.g.
  `tables.mutations.add_row(u, 100, "A")` or `tables.iedges.add_row(child, parent, ...)`. An
  iedge has four coordinates, which are easy to confuse, so they must be given by keyword, e.g.
  `tables.iedges.add_row(1, 0, child_left=0, child_right=100)`. The fields of an iedge row are in
  the same order, starting with `child` and `parent`.
- **Child before parent** Wherever both appear, the child comes before the parent, and child
  coordinates before parent coordinates: in arguments, in the fields and columns of an iedge, in
  listings and in prose (e.g. "child and parent coordinates"). An iedge belongs to its child: a node's
  iedges cover non-overlapping intervals of its genome, and their parent coordinates say where
  each interval came from. Putting the child first also means that code written for
  _tskit_'s `edges.add_row(left, right, parent, child)` fails, rather than silently creating the
  wrong edges.
- **Node flags** As in _tskit_, the `flags` of a node are 32 bits, and are kept unchanged when
  converting to and from tree sequences. _tskit_ reserves bits 0-15 for itself (so far, only
  `NODE_IS_SAMPLE`, bit 0, is defined), and bits 16-31 are free for other programs, which don't
  coordinate their use of them (e.g. _msprime_ uses bits 17-22), so a flag in bits 16-31 can
  arrive with a tree sequence from another program. So:
  - Bits 0-9 mean the same as in _tskit_.
  - Bits 10-15 are for the core of _giglib_, used from bit 10 (1024) upwards. They are in the
    range that _tskit_ reserves, but _tskit_ uses its bits from 0 upwards, so is very unlikely
    ever to use these, and, unlike bits 16-31, they can't arrive with another program's flags. So far, only bit 10 is defined:
    {data}`~giglib.NODE_HAS_RECOMBINATION_RATE` (see {ref}`sec_design_recombination_map_nodes`).
  - Bits 16-31 are for `giglib.tools` and other applications. The tools avoid the bits that other
    programs are known to use, and list the bits they use in {ref}`sec_tools`.
- **Mutation flags** follow the same rules as node flags, although _tskit_ mutations have no flags.
  So far, only bit 10 is defined: {data}`~giglib.MUTATION_IS_MARK`, which makes a row a *mark*,
  changing no base (see {ref}`sec_design_mutations_marks`).
- **Positions and chromosomes** A position always comes before the chromosome it refers to, and
  the chromosome is always given by keyword, e.g. `gig.allele_at(u, 100, chromosome=1)`,
  `gig.haplotype(u, chromosome=1, left=0, right=50)` or
  `tables.mutations.add_row(u, 100, "A", chromosome=1)`. Where a method returns a single value or
  sequence for a node (e.g. `allele_at`, `haplotype` or `sequence_length`), `chromosome` defaults
  to `0`. Where a method returns a collection, or a value that can be combined over chromosomes
  (e.g. `iedges_for_child`, `mutations_for_node`, `ids_for_child` or `max_pos`), it defaults to
  `None`, meaning all chromosomes. Named tuples follow the same order, e.g.
  {class}`~giglib.Locus` `(position, chromosome)`, {class}`~giglib.Segment`
  `(left, right, chromosome)`, `MutationTableRow(node, position, chromosome, ...)`, and iedges,
  whose `child_chromosome` and `parent_chromosome` fields follow the coordinates. Since the field
  names match the argument names, a `Locus` or `Segment` can be passed using `**`, e.g.
  `gig.allele_at(u, **locus)` or `gig.haplotype(u, **segment)`. An orientation
  (e.g. whether one genome is inverted relative to another) belongs to a pair of positions, so is
  stored alongside them, rather than in a `Locus`.
- **tskit-style names** Some _tskit_ names that do not exist in _giglib_ (e.g. `gig.num_nodes`,
  `gig.samples()`, `gig.node(u)`, `gig.edges()` and `tables.edges`) are provided for convenience,
  but emit a `giglib.TskitNameWarning` suggesting the _giglib_ equivalent (e.g. `len(gig.nodes)`).
  These warnings can be silenced in the usual way, e.g.
  `warnings.simplefilter("ignore", giglib.TskitNameWarning)`.

(sec_usage_tskit_differences)=

## Differences from _tskit_

- **Iedges** Intervals in a GIG as defined by giglib are stored
  in the iedges table, which has a `child_left` and `parent_left` column rather than a simple `left`
  column as in _tskit_ (and similarly for `right`). We use the term `iedge` rather than simply `edge`
  to indicate that this is a denormalised table that contains an interval (`i`) as well as the
  child and parent coordinates that represent an `edge` in the graph. That means a single graph edge
  can be represented by multiple disjoint intervals in the `iedges` table. If the parent
  coordinates are the same as the child's (i.e. the interval is not moved or inverted), they can
  be omitted, and `child_left` defaults to 0, so e.g. `tables.iedges.add_row(1, 0, child_right=100)`
  means that node 1 inherits positions 0 to 100 from node 0, unchanged. If no coordinates are given,
  the iedge covers position 0 only (like the default sequence length of 1 in _msprime_), which is
  handy for building simple trees, e.g. `tables.iedges.add_row(1, 0)`.
- **Tables and Graphs** `Tables` and `Graph` correspond to _tskit_'s `TableCollection` and
  `TreeSequence` (see {ref}`sec_usage_overview`).
- **Chromosomes** The API includes the possibility of having genetic material on different chromosomes.
  This is implemented using two extra columns in the iedges table (see
  https://github.com/hyanwong/giglib/issues/11 for the rationale)
- **Object access** Information stored in GIG tables can be accessed using square brackets, and
  the `len()` function should work, so the canonical usage looks like `gig.nodes[0]`, `len(gig.nodes)`,
  and `[u.id for u in gig.nodes]` rather than the equivalents in _tskit_ (`ts.node(0)`, `ts.num_nodes`,
  and `[u.id for u in ts.nodes()]`.
- **Internal iedge order** The iedges in a GIG are sorted such that all those for a given child are
  adjacent (rather than all edges for a parent being adjacent as in _tskit_). Moreover, iedges are
  sorted in decreasing order of child time, so that edges with more recent children come last. Since
  edges for a given child are adjacent, child intervals for those edges cannot overlap. Edges for a
  given child are ordered by left coordinate, which helps algorithmic efficiency. The internal
  `gig.iedges_for_parent(u)` method returns iedges for a parent in the order expected by tskit.
- **No `.trees()` iterator** A tree sequence lists its local trees in order along coordinates that
  all genomes share, but a GIG has no shared coordinates. Instead, `gig.tree_below(u, x)` gives
  the local tree below one position of one genome (see {ref}`sec_concepts_local_trees`).
- **Algorithms on tables** Unlike _tskit_, some fundamental algorithms such as `find_homology` and
  `simplify` can be run directly on a set of tables.
  For this to work, the tables need to conform to certain validity criteria, recorded as separate
  validity flags, which can be checked as rows are added, or in bulk with `tables.validate()`.
  This allows use of the GIG structure during generation of the tables, without having the substantial
  overhead of continually having to freeze them into an immutable graph. This makes forward simulation
  feasible. See {ref}`sec_validation`.
- **Infinite node times** A node can be at time +inf: a root of unknown age, older than every
  other node, e.g. a common ancestor of a simulation's founders, through which they are
  homologous. A tree sequence can't have one, so `to_tree_sequence()` needs a finite time for it
  (`infinite_time`).
- **Replacing rows** As in _tskit_, a node can be changed by replacing its row, e.g.
  `tables.nodes[u] = tables.nodes[u]._replace(flags=0)` (using the `_replace()` method of the
  named tuple, where _tskit_ has `replace()`).
- **Metadata** Rows of the node, individual and mutation tables have metadata, and so do the tables
  as a whole (`tables.metadata`, also available as `gig.metadata`, like _tskit_'s top-level
  metadata). There are no metadata schemas (yet): metadata can be any Python object that can be
  copied (with `copy.deepcopy`) and compared (with `==`), e.g. a dict of strings, numbers and
  lists (but not NumPy arrays, whose `==` compares element by element). `gig.metadata` is the
  GIG's own metadata, not a copy, so it shouldn't be changed in place: change the metadata of
  `gig.dump_tables()` instead. A program that writes top-level metadata should keep its entries
  under a key of its own (as _SLiM_ does, under `"SLiM"`), so that they can coexist with other
  programs' metadata. Metadata is kept, decoded, by `from_tree_sequence()` (except that the
  empty bytes `b""` of a row in a table without a schema, or of the top-level metadata without a
  schema, becomes `None`), and written by
  `to_tree_sequence()`, which needs it to be bytes, or writable as JSON (with _tskit_'s
  permissive JSON schema). To save a GIG to a file, metadata must be writable as JSON (see
  {ref}`sec_usage_saving`).
- **Mutations, but no sites** Each mutation records its position in the coordinates of the node it
  lies above, so there is no sites table, and ancestral states are given by mutations above roots
  (see {ref}`sec_usage_mutations` below).
- **Mutation flags** Mutation rows have `flags`, as nodes do, e.g. to make a row a *mark*, which
  changes no base (see {ref}`sec_design_mutations_marks`). Mutations converted from a tree sequence
  have flags 0. When converting to a tree sequence, marks are left out, and the flags of other
  mutations are lost.

## Examples

See also {ref}`sec_examples` for longer, runnable examples, such as a simple forward simulation.

As with a _tskit_ tree sequence, a GIG is immutable, so to create one from scratch you
need to make a set of `Tables` and freeze them using the `.graph()` method (which validates
the tables, and builds indexes for fast lookup):

```python
import giglib as gigl

tables = gigl.Tables()
tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE)
tables.nodes.add_row(1, flags=0)
# Add an inversion
tables.iedges.add_row(0, 1, child_left=0, child_right=1, parent_left=1, parent_right=0)
gig = tables.graph()
assert len(gig.nodes) == 2
assert len(gig.iedges) == 1
assert len(gig.sample_nodes()) == 1
assert list(gig.sample_nodes().ids) == [0]
assert gig.iedges[0].is_inversion()
```

(sec_usage_mutations)=
### Mutations

Mutations are converted when creating a GIG from a tree sequence. Since there is no sites table,
each site's ancestral state becomes an extra mutation (with unknown time) above each root of the
local tree at that site. The alleles of a node are decoded by tracing each position up through
the iedges to the most recent mutation above it, so the haplotypes of the samples are the same
as those from _tskit_:

```python
import msprime
import giglib as gigl

ts = msprime.sim_ancestry(3, sequence_length=50, recombination_rate=0.01, random_seed=2)
ts = msprime.sim_mutations(ts, rate=0.02, random_seed=2)
gig = gigl.Graph.from_tree_sequence(ts)
print(ts.num_sites, "sites and", ts.num_mutations, "mutations in the tree sequence")
print(len(gig.mutations), "mutations in the GIG")  # also has one ancestral state per root per site
for u, alignment in zip(ts.samples(), ts.alignments()):
    assert gig.haplotype(u) == alignment
# 4 sites and 4 mutations in the tree sequence
# 8 mutations in the GIG
```

Positions with no mutations above them have no known allele, so are shown as missing data (`N`).
This matches `ts.alignments()` without a reference sequence (giglib does not yet support
reference sequences).

The coordinates of a mutation are those of the node it lies above, so rearrangements are
handled automatically. Here a child carries a duplicated copy of the first 5 bases of its
parent's genome, so a mutation above the parent is inherited twice, while a mutation above the
child affects only one copy:

```python
tables = gigl.Tables()
root = tables.nodes.add_row(time=2)
parent = tables.nodes.add_row(time=1)
child = tables.nodes.add_row(time=0, flags=gigl.NODE_IS_SAMPLE)
tables.iedges.add_row(parent, root, child_right=10)
tables.iedges.add_row(child, parent, child_right=10)
# a duplicated copy of parent positions 0-5
tables.iedges.add_row(child, parent, child_left=10, child_right=15, parent_left=0, parent_right=5)
for position, base in enumerate("ACGTACGTAC"):
    tables.mutations.add_row(root, position, base)  # ancestral states (with unknown times)
tables.mutations.add_row(parent, 2, "T", time=1.5)
tables.mutations.add_row(child, 13, "G", time=0.5)
tables.sort()
gig = tables.graph()

print(gig.haplotype(root))  # ACGTACGTAC
print(gig.haplotype(parent))  # ACTTACGTAC
print(gig.haplotype(child))  # ACTTACGTACACTGA
print(gig.allele_at(child, 12))  # T
```

The examples above all use chromosome 0, the default. Other chromosomes are given by keyword, e.g.
`tables.mutations.add_row(u, 3, "A", chromosome=1)` or `gig.allele_at(u, 3, chromosome=1)`
(see {ref}`sec_usage_consistency`).

As elsewhere in the API, the `Graph` returns objects, and the tables return IDs:
`gig.mutations_for_node(child)` gives `Mutation` objects, while
`gig.tables.mutations.ids_for_node(child)` gives an array of mutation IDs. Mutation times may be
{data}`~giglib.UNKNOWN_TIME` (use {func}`~giglib.is_unknown_time` or `mutation.is_time_known()`
to check). Where several mutations above a node are at the same position, the order in the table
decides which is the most recent.

Some details to be aware of:

- **Inversions** Alleles inherited through an inversion are read from the other strand, so are
  complemented when decoded (e.g. `A` becomes `T`). Alleles that can't be complemented, such as
  `0` and `1`, are left unchanged. The complements used are in `tables.allele_complements`.
- **Multi-base alleles** A mutation is at a single position, but its derived state can be several
  bases long (e.g. a small insertion). This is allowed, with fewer guarantees, but it is better to
  represent indels using iedges with different child and parent coordinates.
- **Sequence length** A node's length comes from the iedges above and below it, and the mutations
  above it (which give the bases of inserted material, as it has no parent). So a node with no
  iedges or mutations has length 0, and missing data at the end of a genome is not counted: pass
  `right=` to `gig.haplotype()` to decode it.
- **Algorithms** `simplify()` and `remove_non_ancestral_nodes()` keep the mutations needed by
  the remaining nodes, and `trim_to_ancestry()` leaves the mutations unchanged. By default, `decapitate()` adds mutations (with unknown times) where needed,
  so that the haplotypes of the remaining nodes are unchanged. With `discard_old_mutations=True`, old
  mutations are simply removed, as in _tskit_, so alleles may become missing:

  ```python
  print(gig.decapitate(1.5).haplotype(1))  # the child is now node 1: ACTTACGTACACTGA
  print(gig.decapitate(1.5, discard_old_mutations=True).haplotype(1))  # NNNNNNNNNNNNNGN
  ```

- **Converting to _tskit_** `gig.to_tree_sequence()` converts one chromosome (by default 0), and
  `gig.to_tree_sequences()` each chromosome to its own tree sequence, as a tree sequence has a
  single coordinate system. They only work for chromosomes without rearrangements, where all roots
  at each site agree on the ancestral state, and are mainly intended for testing. (Each tree
  sequence keeps all the GIG's nodes, with the same IDs, so nodes with nothing on that chromosome
  are isolated in it, until simplified away.) Nodes at time +inf need a finite time in a tree
  sequence, given by `infinite_time`.
- **The local tree of a position** `gig.tree_below(u, x)` gives the genealogy of position `x` of
  genome `u` and of every copy of it in the samples, as a {class}`~giglib.LocalTree`, whose nodes
  are positions of genomes ({class}`~giglib.NodePosition` objects). Its root is the position of
  `u`, each copy is a sample, so a genome with two copies (e.g. after a duplication) has two, and
  the other nodes are every position on the lineages between them. Unlike `to_tree_sequence()`,
  this works for any GIG, and `u` can be any node, e.g. the node of origin of a transposable
  element, or a recent ancestor for a smaller tree: only the descendants of the position are
  visited, never anything above `u`. For the tree that contains position `x` of a sample, start
  from the top of its lineage, where the position has no parent:
  `top = gig.tables.lineage(sample, x)[-1].node_position`, then
  `gig.tree_below(top.node, **top.locus)`. `tree.to_tree_sequence()` converts the tree to a
  _tskit_ tree sequence of one tree (e.g. to draw it), with a node for each position; nodes at
  time +inf need a finite time, given by `infinite_time`. See {ref}`sec_design_local_trees`.

For the full design, and the reasons behind it, see {ref}`sec_design_mutations`.

(sec_usage_saving)=
### Saving and loading

:::{warning}
Saving and loading are **experimental**: the file format is versioned, but a file may not
be loadable by other versions of giglib (see {ref}`sec_design_file_format`).
:::

A GIG can be saved to a file with {meth}`~giglib.Graph.dump`, and loaded with {func}`giglib.load`,
which validates it. Tables can also be saved, even if they aren't valid (e.g. part way through
a simulation), with {meth}`~giglib.Tables.dump`, and loaded, unvalidated, with {meth}`~giglib.Tables.load`.
Files are [Zarr](https://zarr.dev) v3 stores: given a path, a single zip file, which by convention
has the extension `.gig` (e.g. `example.gig`). This needs the optional `zarr` package (`pip install giglib[zarr]`, or `pip install "zarr>=3"`).

```{code-cell}
import os
import tempfile

import giglib as gigl

tables = gigl.Tables(time_units="generations")
tables.nodes.add_row(0, flags=gigl.NODE_IS_SAMPLE, metadata={"name": "child"})
tables.nodes.add_row(1)
tables.iedges.add_row(0, 1, child_right=10, parent_left=10, parent_right=0)  # an inversion
tables.mutations.add_row(1, 3, "A")
gig = tables.graph()

with tempfile.TemporaryDirectory() as tmpdir:
    path = os.path.join(tmpdir, "example.gig")
    gig.dump(path)
    loaded = gigl.load(path)
assert loaded.tables == gig.tables
```

Everything in the tables is saved: every row, in order (including the provenance records), with
the time units, the allele complements and the metadata. The indexes are rebuilt when loading, but the validity flags are
not saved: {func}`giglib.load` validates the tables (as {meth}`~giglib.Tables.graph` does), but
{meth}`giglib.Tables.load` doesn't, so call {meth}`~giglib.Tables.validate` before using methods
that need valid tables, such as {meth}`~giglib.Tables.find_homology`.
**Metadata is saved as JSON**, so it can be saved only if it is `None`, or made of `bool`,
`int`, `float` (finite), `str`, `list` and `dict` (with `str` keys), which JSON loads unchanged.
Anything else, such as a tuple (which would be loaded as a list), bytes, or a numpy number,
raises an error naming the row, and no file is written.

(sec_usage_provenance)=
### Provenance

As in _tskit_, the tables have a provenance table (`tables.provenances`, a
{class}`~giglib.tables.ProvenanceTable`), which records how
they were made: one row for each operation recorded, with a `timestamp` and a `record` (a JSON
string, following _tskit_'s provenance schema, with the operation's parameters under
`"parameters"`). The records are kept when tables are copied, saved and loaded, and converting
to or from a tree sequence copies them and adds a record of the conversion. The operations
that add a record are the larger ones: the conversions, {meth}`~giglib.Tables.simplify` (unless
`record_provenance=False`), and each run of a simulator, with the simulator's parameters and the
run's random seed (drawn and recorded if none is given), so that the run can be repeated.
Provenance records what it can, rather than everything: as in _tskit_, large or complex objects
don't belong in it, and a value that JSON can't hold is recorded by its `repr()`, with a warning
(see {func}`giglib.provenance.jsonable`).

```{code-cell}
import json

import msprime

ts = msprime.sim_ancestry(2, sequence_length=100, random_seed=1)
gig = gigl.Graph.from_tree_sequence(ts).simplify()
for row in gig.provenances:
    print(row.timestamp, json.loads(row.record)["parameters"]["command"])
```

Comparing tables with `==` includes their provenance, so tables made by different runs differ at
least in their timestamps: compare them with {meth}`~giglib.Tables.equals`, with `ignore_timestamps=True`
or `ignore_provenance=True`. Like metadata, provenance describes the tables, and is never checked
against them.

(sec_usage_simulations)=
### Simulations

Some simple simulators, forward and backward in time, are provided in the experimental
{ref}`giglib.tools.simulation <sec_tools_simulation>` package, whose page describes each of them,
what limits a realistic simulation, and how to start one from a realistic population. The
forward-time simulators extend the code in the _tskit_
[forward-time simulation tutorial](https://tskit.dev/tutorials/forward_sims.html). The important
difference is that crossovers are placed at homologous positions in the two parents, using the
{ref}`recombination tools <sec_tools_recombination>`, which are built on
{meth}`~giglib.Tables.find_homology`. In principle they could be the basis of a pangenome
simulator, though choosing parameters that give realistic pangenomes would take substantial effort.

For examples of using the simulation code directly, see
[this comment](https://github.com/hyanwong/giglib/issues/86#issuecomment-1970029273)
or [this one](https://github.com/hyanwong/giglib/issues/82#issuecomment-1972153550) (written
when the simulators were in the test suite, so import them from the modules of
`giglib.tools.simulation` instead, e.g. `giglib.tools.simulation.one_break_inversions`).
