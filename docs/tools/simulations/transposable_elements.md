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

(sec_tools_simulation_transposable_elements)=

# Transposable elements, forward in time

`DTWF_TE_sim` is a forward-time simulator (see {ref}`sec_tools_simulation`) of one family of
transposable elements (TEs), whose copies copy themselves to new places in the genome
(copy-and-paste transposition) ({issue}`412`; the design is in
{ref}`sec_design_simulators_tes`). It is a first model of TEs, and a test of keeping a
simulator's state as a *cache* that can be rebuilt from the GIG.

- **Founders:** the family has a node of its own, its *node of origin*, whose genome is the
  element. The founders all inherit their genomes from one *founder genome*, whose copies inherit
  the element from the node of origin, so all copies are homologous, and the rest from the default
  homology root. (So each founder has one iedge, however many copies there are.)
- **Competent copies:** a copy can transpose if it is a whole copy of the element, in one
  orientation, none of its positions has a mutation on its path back to the node of origin, and
  its *activity site* (its first base) isn't silenced. So a copy that is mutated, or broken by
  an insertion or by a crossover with part of another copy, can become whole and unmutated
  again through a later crossover between two copies broken in different places (*repair by
  recombination*): dead copies are *resurrectable*.
- **Each meiosis:** one crossover (as for the
  {ref}`microsatellite simulator <sec_tools_simulation_microsatellites_forward>`); then each
  competent copy makes a new copy with probability `transposition_rate`, inserted at a random
  place, in a random orientation, and is excised (left out of the child's genome, a deletion)
  with probability `excision_rate` (default 0); then each unmutated position of the element is hit with
  probability `1 - exp(-mutation_rate)`, and the mutation is recorded in the GIG; then each
  competent copy is silenced with probability `silencing_rate` (default 0, e.g. by the host),
  recorded as a mark (a mutation row that changes no base, with the flag
  {data}`~giglib.tools.simulation.transposable_elements.TE_MARK`) at its activity site.
- **Silencing can't be repaired:** a copy's identity is its activity site, so a copy made whole
  by recombination takes its activity site, and its fate, from one of the copies it is made
  from. Silencing is permanent, while mutations elsewhere in a copy can be repaired.
- **Selection:** if a `fitness` function is given, each parent is chosen with probability
  proportional to its fitness, `fitness(copies, length)`, a function of its number of competent
  copies and its genome length (each in both genomes): viability selection, as in the classic
  theory of copy number (see {ref}`sec_design_simulators_tes`). Otherwise all individuals have
  the same chance. The simulator doesn't keep the dead copies, but with one family of elements
  and no other changes in length, the genome length counts all the element's material, dead or
  alive, so selection on it is selection against all insertions (see below).

As any piece of the element might become part of a competent copy later, the simulator keeps
every unmutated *piece* of the element in the current genomes (`sim.pieces`), and works out the
competent copies (`sim.copies`) from them.

```{code-cell}
from giglib.tools.simulation.transposable_elements_forward import DTWF_TE_sim

sim = DTWF_TE_sim(
    30, [50, 150, 250], transposition_rate=0.3, mutation_rate=0.01, min_chain_length=40, max_gap=5
)
gig = sim.run(num_diploids=6, seq_lens=[400], gens=12, random_seed=1)
current = [u for nodes in sim.pop.values() for u in nodes]
print({u: len(copies) for u, copies in sim.copies.items()})
```

{func}`~giglib.tools.simulation.transposable_elements.element_pieces` and
{func}`~giglib.tools.simulation.transposable_elements.competent_copies` work the same thing out
from the GIG alone, by tracing the element down from the node of origin
({meth}`~giglib.Graph.trace_down`), leaving out each position from the genome where it is
mutated or silenced. The rule depends only on what happened to each position, which is what
simplification keeps, so the rebuild gives the same copies before and after simplifying:

```{code-cell}
from giglib.tools.simulation.transposable_elements import competent_copies, element_pieces

assert element_pieces(gig, nodes=current) == sim.pieces
assert competent_copies(gig, nodes=current) == sim.copies

tables = gig.tables.copy()
node_map = tables.simplify()
simplified = competent_copies(tables.graph(), nodes=node_map[current])
assert simplified == {node_map[u]: copies for u, copies in sim.copies.items()}
```

## Live and dead copies

The simulator keeps only the pieces that could still be part of a competent copy, but each
genome's length is known too (`sim.genome_lengths`). With one family of elements and no other
changes in length, a genome's length is that of its founders, plus the element's length for each
copy gained, dead or alive (partial pieces count in proportion to their length). So it gives the
total number of copies, as copies' worth of the element's material, and the dead copies are the
rest. This is exact if `max_gap` is 0; otherwise a crossover can bridge a small gap, duplicating or
deleting a few positions. Here, in a small population with no selection, the competent copies
are lost after a while (to mutation, silencing and drift), leaving dead copies, whose number is
then set by drift alone:

```{code-cell}
import matplotlib.pyplot as plt
import numpy as np

element_length, founder_copies, founder_length = 30, [50, 150, 250], 400
outside = founder_length - element_length * len(founder_copies)  # (not the element)
sim = DTWF_TE_sim(
    element_length,
    founder_copies,
    transposition_rate=0.05,
    mutation_rate=0.002,
    silencing_rate=0.01,
    min_chain_length=40,
    max_gap=0,
    simplify_interval=10,
)
sim.run(num_diploids=20, seq_lens=[founder_length], gens=1, random_seed=1)
live, total = [], []
for generation in range(150):
    sim.run_more(20, 1)
    live.append(np.mean([len(copies) for copies in sim.copies.values()]))
    total.append(np.mean([(length - outside) / element_length for length in sim.genome_lengths.values()]))
plt.plot(live, label="competent")
plt.plot(np.array(total) - np.array(live), label="dead (from the genome length)")
plt.xlabel("generation")
plt.ylabel("mean copies per genome")
plt.legend()
plt.show()
```

The {func}`~giglib.tools.annotations.descent` of the element finds every piece of it, dead or
alive, from the GIG alone, so gives exact counts afterwards, e.g. for the genomes sampled at the
end.

Keeping every unmutated piece, rather than only the competent copies, costs time and memory that
grow with all the element's material, dead or alive. The
{ref}`second simulator <sec_tools_simulation_transposable_elements_marks>` has a faster rule
("once dead, always dead": dead copies aren't resurrectable), and records each death in the GIG
as a mark.

## The genealogy of the copies

The copies of the element in a set of genomes have a genealogy of their own:
{meth}`~giglib.Graph.tree_below`, from a position of the node of origin (here the activity site,
the element's first position), traces it down to every copy, and gives the tree their lineages
form, as a {class}`~giglib.LocalTree` whose nodes are positions of genomes. Lineages merge where
copies share an ancestor: either the same copy in an ancestral genome, or, for copies in one
genome, the copy that one of them was made from by transposition. So one genome can have several
copies in the tree, which a tree whose nodes are genomes (as in _tskit_) couldn't show. Copies
descended from different founder copies only meet at the root, the node of origin, at time +inf.

Here, the copies in two individuals of the last generation, coloured by genome, and labelled with
the position of the copy in its genome. To draw the tree, it is converted to a _tskit_ tree
sequence, with a node for each position, giving the root a finite time (`infinite_time`), and
simplified to keep only the copies and the points where lineages merge:

```{code-cell}
import collections

from IPython.display import HTML, display
from matplotlib.colors import to_hex

sim = DTWF_TE_sim(
    30, [50, 250], transposition_rate=0.1, mutation_rate=0.002, min_chain_length=40, max_gap=5
)
gig = sim.run(num_diploids=10, seq_lens=[400], gens=20, random_seed=6)
genomes = [u for nodes in list(sim.pop.values())[:2] for u in nodes]
tree = gig.tree_below(sim.origin_node, 0, samples=genomes)
print("Copies in each genome:", collections.Counter(copy.node for copy in tree.samples()))
ts = tree.to_tree_sequence(infinite_time=30).simplify()  # (the founders are at time 20)
colours = {u: to_hex(plt.cm.tab10(i)) for i, u in enumerate(genomes)}
labels = {}
style = ""
for u in ts.samples():
    copy = ts.node(u).metadata
    labels[u] = str(copy["position"])
    style += f"#copy_tree .n{u} > .sym {{fill: {colours[copy['node']]}}}"
svg = ts.draw_svg(
    size=(700, 320),
    node_labels=labels,
    style=style,
    y_axis=True,
    x_axis=False,  # (the tree sequence is of a single position)
    root_svg_attributes={"id": "copy_tree"},
)
display(HTML(f'<div style="overflow-x: auto">{svg}</div>'))
```

## The rest of the genome: a pool of unlinked copies

TEs move between chromosomes, but the simulator follows only one chromosome, the *focal*
chromosome. The copies in the rest of the genome can be kept without their physical locations,
as *unlinked copies*, in each genome's *pool* (see {ref}`sec_design_simulators_te_unlinked`):

- **Where they are:** the pool is an extra chromosome, with ID
  {data}`~giglib.tools.simulation.transposable_elements.POOL` (1), holding the copies one after
  another, each whole and forwards. It is only a container: a position in it says which copy, not
  where the copy is.
- **Inheritance:** each copy in the pool of each of a parent's two genomes is passed on with
  probability 1/2, independently, with no crossovers.
- **New copies:** each lands on the focal chromosome with probability `focal_share` (e.g. its
  share of the genome's length), and otherwise is added to the pool. Copies in the pool transpose
  as other competent copies do, so copies move both ways.
- **Dead copies** in the pool are dropped, as nothing recombines there to bring them back, so the
  simulator only keeps the number of copies in each genome's pool (`sim.pool`), and the rules of
  the two simulators are the same there.
- **Founders** can have copies in the pool too (`pool_copies`).

With the pool alone (`focal_share=0`, and the founders' copies in the pool), nothing is linked, as
in the classic theory of copy number, and the simulations agree with an exact result (see
{ref}`sec_design_simulators_te_theory`). Here, half the new copies go into the pool, and the pools
found from the GIG (with `chromosome=POOL`) are those the simulator keeps:

```{code-cell}
from giglib.tools.simulation.transposable_elements import POOL

sim = DTWF_TE_sim(
    30,
    [50, 250],
    pool_copies=2,
    focal_share=0.5,
    transposition_rate=0.1,
    mutation_rate=0.002,
    min_chain_length=40,
    max_gap=5,
)
gig = sim.run(num_diploids=10, seq_lens=[400], gens=20, random_seed=6)
current = [u for nodes in sim.pop.values() for u in nodes]
print("Copies in each pool:", [sim.pool[u] for u in current])
print("Competent copies on the focal chromosome:", [len(sim.copies[u]) for u in current])
assert competent_copies(gig, nodes=current, chromosome=POOL) == {
    u: [(30 * k, False) for k in range(sim.pool[u])] for u in current
}
```

## Continuing a saved simulation

A GIG saved by the simulator is enough to continue it. Each run records the simulator's
parameters in the GIG's provenance (see {ref}`sec_usage_provenance`), so
{meth}`~giglib.tools.simulation.dtwf.DTWF_simulator.from_graph` makes a simulator with the same
parameters. Then its `run_from_graph()` method (of both TE simulators) works out the copies of the founders (the sample nodes at time 0) from the GIG alone, and continues
from them:

```{code-cell}
import os
import tempfile

import giglib

with tempfile.TemporaryDirectory() as tmpdir:
    path = os.path.join(tmpdir, "te.gig")
    gig.dump(path)
    saved = giglib.load(path)
resumed = DTWF_TE_sim.from_graph(saved)
more = resumed.run_from_graph(saved, 10, random_seed=1)
print("Competent copies per genome:", [len(copies) for copies in resumed.copies.values()])
```

```{eval-rst}
.. automodule:: giglib.tools.simulation.transposable_elements_forward
  :members:
```

```{eval-rst}
.. automodule:: giglib.tools.simulation.transposable_elements
  :members:
```
