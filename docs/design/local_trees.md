(sec_design_local_trees)=

# Local trees

**Status: Implemented** ({pr}`456`), apart from the future directions at the end. Discussion:
{issue}`35` (the tree at a position of a sample), {pr}`456`. Related: {ref}`sec_concepts_local_trees`
(what a local tree is), {ref}`sec_design_tracing`, {ref}`sec_design_simplification`.

## Summary

- **A local tree** is the genealogy of one ancestral position: its root is that position, its
  tips are the copies of it in the samples, and its other nodes are the positions that their
  lineages pass through (see {ref}`sec_concepts_local_trees`).
- **Its nodes are positions of genomes, not genomes.** So {meth}`~giglib.Graph.tree_below`
  returns a {class}`~giglib.LocalTree`, _giglib_'s own structure, modelled on `tskit.Tree`,
  whose nodes are {class}`~giglib.NodePosition` objects. It can be converted to a _tskit_ tree
  sequence of one tree when needed (e.g. to draw it, or for _tskit_'s statistics).
- **The root is always the starting position,** and **every position on the lineages is kept**,
  including those with one child ("unary" nodes).
- **No arrays yet.** _tskit_'s array access (e.g. `Tree.parent_array`) is efficient because of how
  _tskit_ lays out its memory. Whether that is possible for _giglib_ is left for later.

## Why not return a _tskit_ tree

A node of a _tskit_ tree is a whole genome, and appears at most once in a tree. In a GIG, a genome
can carry several copies of a position (e.g. after a duplication, or the transposition of a
transposable element), which are different tips of the same local tree. An earlier version of
{meth}`~giglib.Graph.tree_below` returned a _tskit_ tree sequence with a node for each *position*,
recording the genome in its metadata. That works, but:

- the _tskit_ node IDs aren't the GIG's node IDs, and two tips can belong to the same genome
  without the tree knowing it: anything about genomes has to be decoded from the metadata;
- _tskit_ can't have infinite times, so a tree rooted at a node at time +inf (e.g. the node of
  origin of a transposable element, or the default homology root of a simulation) needed an
  `infinite_time`, or else the lineages were cut short below the root, leaving a forest;
- _tskit_'s `simplify()`, which removed the unary nodes, also removed a root with one child, so
  the starting position was only kept with a further option.

A structure of _giglib_'s own avoids all three: its nodes are positions, it can have infinite
times, and it keeps what it is given.

## `LocalTree`

Each node of the tree is a {class}`~giglib.NodePosition` `(node, locus)`, which is hashable, so the
methods take and return them directly, with no separate IDs:

- `root`: the starting position;
- `parent(p)` and `children(p)` (`None`, or no children, at the root and the tips);
- `time(p)`: the time of the node (which can be +inf);
- `sign(p)`: 1 if the position is in the same orientation as the root, -1 if reversed (e.g. a
  copy in an inverted region);
- `samples()`: the copies in the sample genomes, in order of genome, chromosome and position. A
  sample can also be an internal node (e.g. an ancient sample, ancestral to others);
- `nodes()`: every node, root first (in preorder), and `len(tree)`;
- `to_tree_sequence(infinite_time=None)`: a _tskit_ tree sequence of one tree, with a node for
  each position, whose metadata gives its `node`, `position`, `chromosome` and `sign`. Nodes at
  time +inf need `infinite_time`. The unary nodes are kept, so `ts.simplify()` removes them, if
  only the branch points are wanted (including the root if it has one child, unless given
  `keep_input_roots=True`).

The names follow `tskit.Tree` where the meaning is the same. The object is immutable, and is
complete when it is returned: nothing is built lazily.

## Names

- **`Graph.tree_below(u, x)`, not `local_tree(u, x)`.** The tree's root is position `x` of `u`,
  so it is the tree *below* that position. `local_tree(u, x)` would read as "the tree at position
  `x` of `u`", as _tskit_'s `ts.at(x)` is, and `local_tree(sample, x)` would quietly give a tree
  of just the sample. "Tree" rather than "local tree" follows _tskit_'s `ts.trees()` and
  `ts.first()`, whose trees the docs also call local trees.
- **`LocalTree`, not `Tree`,** to tell it apart from `tskit.Tree`: its nodes are positions, not
  genomes.

## What is kept

- **The root is the starting position, always.** The lineage of every copy reaches it, as the
  copies descend from it, so there is always exactly one tree, whatever the root's time. The root
  has a single child if only one lineage reaches it.
- **Every position on the lineages is kept**, from each copy up to the root: the unary nodes as
  well as the branch points. This is what the graph records, and it keeps the tree faithful (e.g.
  the time and genome of each step, and where an ancestral genome passed the position on). A
  tree of branch points only is a `simplify()` away, after converting to _tskit_ (with
  `keep_input_roots=True` to keep the root if it has one child).
- **Only the lineages of the samples' copies.** Positions that descend from the root but lead to
  no copy in the chosen samples aren't included.

## How it is built

The position is traced down the graph ({meth}`~giglib.Graph.trace_down`) to find its copies in the
samples; then each copy's lineage is traced up ({meth}`~giglib.Tables.lineage`) until it meets a
position already in the tree (with `until`), or the root. Only the descendants of the starting
position are visited, never anything above it, so the cost of tracing grows with the part of the
genealogy below the position, not with the whole graph: e.g. in a single-origin simulation, a
tree from an ancestor 20 generations back has 15 tips, against 2147 from the top.

A single descent could build the tree, as each copy reached at a child came from one position of
its parent, but {meth}`~giglib.Graph.trace_down` doesn't record where each segment came from (and
merges adjacent segments). Tracing back up costs a step for each node of the tree, which is small
next to the descent, and records only the lineages that lead to the chosen samples.

## Future directions

- **Array access**, as `tskit.Tree` has (`parent_array`, `num_children_array`, `preorder()` as an
  array, ...), with tree nodes numbered and arrays of their genomes, positions and chromosomes.
  Worth adding if a memory layout makes it efficient (e.g. for statistics over many trees), not
  before, and not public until then.
- **Stepping through the local trees along a genome**, the equivalent of `ts.trees()`. As genomes
  don't share coordinates, this would be along one chosen genome: e.g. for each stretch of it whose
  positions share the same tree topology.
- **An option to drop unary nodes** in the `LocalTree` itself, if converting to _tskit_ and
  simplifying proves clumsy.
- **Building it in one descent**, if {meth}`~giglib.Graph.trace_down` were to record the source of
  each segment: only if measurements show the tracing back up matters.
- **The tree that contains a position of a sample** (the question of {issue}`35`) as a method of
  its own, e.g. `tree_containing(sample, x)`, perhaps with a rule for where to stop (e.g. an
  age). For now it is the recipe of climbing the sample's lineage to its top, then
  `tree_below()`.
- **More methods**, e.g. `mrca(p, q)` and branch lengths, as uses arise.
