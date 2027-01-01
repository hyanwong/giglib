<img src="https://raw.githubusercontent.com/hyanwong/giglib/main/docs/_static/giglib_logo.png" alt="giglib logo" width="120" align="right">

# The Genetic Inheritance Graph Library (giglib)

[![Tests](https://github.com/hyanwong/giglib/actions/workflows/tests.yaml/badge.svg)](https://github.com/hyanwong/giglib/actions/workflows/tests.yaml)
[![codecov](https://codecov.io/gh/hyanwong/giglib/branch/main/graph/badge.svg)](https://codecov.io/gh/hyanwong/giglib)

**Genetic ancestry for genomes that rearrange.**

Two kinds of graph are increasingly used to describe genetic variation. [Ancestral recombination graphs](https://tskit.dev/tutorials/args.html) (ARGs) record
how genomes are related through inheritance and recombination, but assume that all genomes line
up base for base. Pangenome graphs capture structural variation between genomes, such as
inversions, duplications, and deletions, but not the genealogy that produced it. A **genetic
inheritance graph** (GIG) combines the two: it records which pieces of DNA each genome
inherited from which ancestor, even when that DNA has been rearranged along the way.

**If you use [tskit](https://tskit.dev), think of giglib as tskit for genomes that rearrange.** A tree
sequence assumes that every genome shares one coordinate system, so position 1000 means the same
thing in every sample. That breaks down as soon as there are inversions, duplications, deletions,
or transposable elements. A GIG drops that assumption: each edge records the inherited interval
in the *child's* coordinates **and** in the *parent's* coordinates. If you know tskit, you already
know most of giglib.

<img src="https://raw.githubusercontent.com/hyanwong/giglib/main/docs/_static/schematic.png" alt="A genetic inheritance graph with a deletion, a duplication, an inversion and recombination, and its table of iedges" width="800"/>

*a. A small GIG with a recombination (normal and unequal causing a duplication), an inversion and a deletion.
Bands show how each inherited interval maps from parent to child coordinates. b. Some of its iedges, each giving
the interval in both the child's and the parent's coordinates. Modified from an idea by
[@duncanMR](https://github.com/duncanMR).*

If the history of some structural variation is known or inferred, it can be stored as a GIG,
from simulations or from real data. For example, here are haplotypes of the human amylase locus
(from [Bolognini et al. 2024](https://doi.org/10.1038/s41586-024-07911-1)), each drawn as the
units it inherits from an ancestral haplotype, beside the genealogy of a flanking region
([details](https://hyanwong.github.io/giglib/examples.html#sec-examples-gigs-amylase)):

<img src="https://raw.githubusercontent.com/hyanwong/giglib/main/docs/_static/amylase.png" alt="Haplotypes of the human amylase locus, with duplicated, deleted and inverted units drawn as arrows, beside the genealogy of the left flank" width="800"/>

📖 **[Documentation](https://hyanwong.github.io/giglib/)** · This is a proof of concept: the API may change at any time.

## Try it

```bash
python -m pip install git+https://github.com/hyanwong/giglib
```

Start from a tree sequence you already have:

```python
import msprime
import giglib as gigl  # 😁

ts = msprime.sim_ancestry(4, sequence_length=100, recombination_rate=0.01, random_seed=1)
ts = msprime.sim_mutations(ts, rate=0.01, random_seed=1)
gig = gigl.Graph.from_tree_sequence(ts)
# giglib calls the connections between nodes "interval-edges" (iedges for short)
# These are equivalent to what tskit calls "edges"
print(len(gig.nodes), "nodes,", len(gig.iedges), "iedges,", len(gig.mutations), "mutations")
assert gig.haplotype(0) == next(ts.alignments())  # the same sequence as tskit gives

ts_again = gig.to_tree_sequence()  # ...and back again
```

Then go somewhere a tree sequence can't follow. Here a child inherits its parent's genome, plus an
extra, inverted copy of the last 50 bases:

```python
tables = gigl.Tables()
parent = tables.nodes.add_row(time=1)
child = tables.nodes.add_row(time=0, flags=gigl.NODE_IS_SAMPLE)
tables.iedges.add_row(child, parent, child_right=100)  # parent coordinates default to the child's
tables.iedges.add_row(child, parent, child_left=100, child_right=150, parent_left=100, parent_right=50)
tables.mutations.add_row(parent, 60, "A")  # an A at position 60 of the parent's genome
gig = tables.graph()

for ie in gig.iedges_for_child(child):
    print(f"child {ie.child_left}-{ie.child_right} <- parent {ie.parent_left}-{ie.parent_right}",
          "(inverted)" if ie.is_inversion() else "")
# child 0-100 <- parent 0-100
# child 100-150 <- parent 100-50 (inverted)

print(gig.allele_at(child, 60), gig.allele_at(child, 139))
# A T
```

The child's genome is now 150 bases long, while its parent's is 100. giglib can still trace
ancestry through the rearrangement, so the parent's `A` appears twice in the child: at position
60, and at position 139, where the inverted copy is read from the other strand, making it a `T`.
Similarly, `gig.find_homology(u, v)` finds which regions of two genomes are homologous (descend
from the same region of a common ancestor), and where those regions sit in each genome. That is enough to build forward
simulations with structural variants and recombination: see the
[Usage](https://hyanwong.github.io/giglib/usage.html#simulations) page.

## Design principles

- **No global coordinate system.** Each genome has its own coordinates, and positions are integers
  (base pairs). There is no global sequence length: a node's length comes from the iedges above and
  below it, and the mutations above it (`gig.sequence_length(u, chromosome=c)`).
- **One parent per position.** Within a child's chromosome, each position is inherited from at
  most one parent. Iedges are grouped by child, so tracing the ancestry of any point upwards
  through the graph is always unambiguous, however rearranged the genomes are.
- **Multiple chromosomes.** A node can carry several chromosomes, and an iedge can move material
  between them (e.g. translocations).
- **Validate only what you need.** Validity is tracked as a set of separate guarantees
  ([`ValidityFlags`](https://hyanwong.github.io/giglib/python-api.html#sec-python-api-tables-validity)),
  such as "parents are older than children" or "iedges for each child are sorted". They are
  checked with `tables.validate()`, which only checks the rows added since it was last called, so
  is cheap to call often. Each table algorithm checks for just the guarantees it needs, and refuses to
  run without them. So algorithms like `tables.find_homology()` can run on growing tables
  during a simulation, without the cost of repeatedly freezing them into a `Graph`. Freezing with
  `tables.graph()` requires all the guarantees, and adds indexes for fast lookup. See
  [Validation](https://hyanwong.github.io/giglib/validation.html).
- **A library, not a simulator.** As with tskit, giglib provides the data structures and
  algorithms that simulators and inference methods can build on.

## Coming from tskit

| tskit | giglib |
|---|---|
| `TableCollection`, `tables.tree_sequence()` | `Tables`, `tables.graph()` |
| `ts.edges()` (`left`, `right`) | `gig.iedges` (`child_left`, `child_right`, `parent_left`, `parent_right`) |
| `ts.node(u)`, `ts.num_nodes` | `gig.nodes[u]`, `len(gig.nodes)` |
| `ts.samples()` | `gig.sample_nodes()` (`Node` objects) or `gig.sample_nodes().ids` (IDs) |
| `ts.tables.nodes.time` | `gig.tables.nodes.time` |
| `ts.sites()`, `ts.mutations()` | `gig.mutations` (no sites table: see below) |
| `site.ancestral_state` | A mutation above a root |
| `ts.alignments()` | `gig.haplotype(u)` (for one node) |
| `ts.simplify()` | `gig.simplify()` |

Where tskit and internal consistency conflict, giglib chooses consistency. A few rules keep the
API predictable:
- `Graph` methods return objects and `Tables` methods return ID arrays, using the same names.
- Collections such as `gig.nodes` support `len()`, indexing and `.ids`.
- Fixed properties are attributes (`gig.nodes`); anything that takes parameters is a method
  (`gig.sample_nodes(time=0)`).

If you type `gig.num_nodes` out of habit, it still works, and a warning tells you the giglib
equivalent.

### What you won't find (yet)

- **No `ts.trees()` equivalent.** A tree sequence lists its local trees in order along coordinates
  that all genomes share, but a GIG has no shared coordinates, so algorithms instead work directly
  on the graph, by tracing intervals up through the iedges. `gig.tree_below(u, x)` gives the
  local tree below one position of one genome, as a `LocalTree`: its nodes are positions of
  genomes rather than whole genomes, as a genome can carry several copies of the position.
- **No sites table.** In tskit a site is a position in the shared coordinate system, so a global
  sites table doesn't make sense for a GIG. Instead, each mutation stores its position in the
  coordinates of the node it lies above, and ancestral states are mutations above roots. There is
  no `ts.variants()` equivalent or reference sequence yet: alleles are decoded one node at a time,
  with `gig.haplotype(u)` or `gig.allele_at(u, position)` (see
  [Mutations](https://hyanwong.github.io/giglib/usage.html#mutations)).

For the full story, see [Concepts](https://hyanwong.github.io/giglib/concepts.html) (how
rearrangements are encoded) and [Usage](https://hyanwong.github.io/giglib/usage.html) (all the
differences from tskit).

## Get involved

giglib is an experiment in what an ARG library for structural variation could look like, and
there are plenty of open questions, from how to simplify a GIG to how to step through the local
trees along a genome. Ideas,
use cases and pull requests are very welcome: see the [issues](https://github.com/hyanwong/giglib/issues).
