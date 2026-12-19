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
  element. Each copy in the founders inherits it from that node, so all copies are homologous,
  and the rest of the founders' genomes from the default homology root.
- **Competent copies:** a copy can transpose if it is a whole copy of the element, in one
  orientation, none of its positions has a mutation on its path back to the node of origin, and
  its *activity site* (its first base) isn't silenced. So a copy that is mutated, or broken by
  an insertion or by a crossover with part of another copy, can become whole and unmutated
  again through a later crossover between two copies broken in different places (*repair by
  recombination*).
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
  proportional to its fitness, a function of its number of competent copies (in both genomes):
  viability selection, as in the classic theory of copy number (see
  {ref}`sec_design_simulators_tes`). Otherwise all individuals have the same chance.

As any piece of the element might become part of a competent copy later, the simulator keeps
every unmutated *piece* of the element in the current genomes (`sim.pieces`), and works out the
competent copies (`sim.copies`) from them.

```{code-cell}
from giglib.tools.simulation.transposable_elements import DTWF_TE_sim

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

Keeping every unmutated piece, rather than only the competent copies, costs time and memory that
grow with all the element's material, dead or alive. The
{ref}`second simulator <sec_tools_simulation_transposable_elements_marks>` has a faster rule
("once dead, always dead"), and records each death in the GIG as a mark.

```{eval-rst}
.. automodule:: giglib.tools.simulation.transposable_elements
  :members:
```
