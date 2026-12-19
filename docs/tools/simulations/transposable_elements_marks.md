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

(sec_tools_simulation_transposable_elements_marks)=

# Transposable elements with marks, forward in time

`DTWF_TE_mark_sim` is a faster alternative to the
{ref}`simulator of transposable elements <sec_tools_simulation_transposable_elements>`
(`DTWF_TE_sim`), with the same founders and parameters, but a different rule for which copies
can still transpose: **once dead, always dead** ({issue}`412`; the design is in
{ref}`sec_design_simulators_tes`).

- **Competent copies:** a copy can transpose if it is a whole copy of the element, in one
  orientation, every piece of which descends from a competent copy in a parent, and which isn't
  mutated or silenced. So a crossover between two competent copies at the same place leaves a
  competent copy, but a copy that is mutated, silenced, or broken (by an insertion, or by a
  crossover with part of a dead copy) dies, and no piece of it makes a competent copy again.
- **Each death is recorded in the GIG, as a mark** (a mutation row that changes no base, see
  {ref}`sec_design_mutations_marks`, with the flag
  {data}`~giglib.tools.simulation.transposable_elements.TE_MARK`) **at the copy's activity
  site**, the position of its first base, on the child in which the copy dies. A mutation is
  also recorded where it falls.
- **Each meiosis:** one crossover, after which the activity site of each of the parents' competent
  copies that the child inherits, but no longer as part of a whole copy, is marked; then
  transposition, as for `DTWF_TE_sim`; then each competent copy is mutated with probability
  `1 - exp(-mutation_rate * element_length)` (as only mutations in competent copies affect the
  ancestry), or else silenced with probability `silencing_rate`, and its activity site is marked.

So a copy is competent exactly when its activity site has no mark on its path back to the node
of origin. Why the rule needs the marks: it is about the history of each copy as a whole, which
simplification doesn't keep (it keeps what happened to each position), so the marks record the
deaths where that history would otherwise be lost.

The simulator keeps only the competent copies of the current genomes (`sim.copies`), each a
whole element, given by its start and orientation, so it needs no work to find which copies can
transpose, and its cache grows only with the competent copies, not with all the element's
material, as `DTWF_TE_sim`'s does.

```{code-cell}
from giglib.tools.simulation.transposable_elements import DTWF_TE_mark_sim

sim = DTWF_TE_mark_sim(
    30,
    [50, 150, 250],
    transposition_rate=0.3,
    mutation_rate=0.01,
    silencing_rate=0.02,
    min_chain_length=40,
    max_gap=5,
)
gig = sim.run(num_diploids=6, seq_lens=[400], gens=12, random_seed=1)
current = [u for nodes in sim.pop.values() for u in nodes]
print({u: len(copies) for u, copies in sim.copies.items()})
print(sum(m.is_mark() for m in gig.mutations), "marks")
```

{func}`~giglib.tools.simulation.transposable_elements.unmarked_copies` works the competent copies
out from the GIG alone, by tracing only the activity sites down from the node of origin
({meth}`~giglib.Graph.trace_down`), one position for each copy, and stopping at marks.
Simplification moves marks down, or removes them where no sample inherits them, as for other
mutations, so the rebuild gives the same copies before and after simplifying, with no metadata,
node flags or extra nodes kept:

```{code-cell}
from giglib.tools.simulation.transposable_elements import unmarked_copies

assert unmarked_copies(gig, sim.origin_node, 30, nodes=current) == sim.copies

tables = gig.tables.copy()
node_map = tables.simplify()
simplified = unmarked_copies(tables.graph(), node_map[sim.origin_node], 30, nodes=node_map[current])
assert simplified == {node_map[u]: copies for u, copies in sim.copies.items()}
```

The two simulators can be compared: dead copies can be repaired by recombination in
`DTWF_TE_sim` (unless silenced), but not here. The functions and classes of both are documented
on the {ref}`page of the first <sec_tools_simulation_transposable_elements>`.
