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

(sec_tools_simulation_one_break)=

# One crossover, avoiding inversions

`DTWF_one_break_no_rec_inversions_slow_sim` is a forward-time simulator (see
{ref}`sec_tools_simulation`) with recombination. Each meiosis has one crossover, placed by
using {meth}`~giglib.Tables.find_homology` to find positions in the two parent genomes
that are homologous. If those positions are in opposite orientations (i.e. in an inversion
relative to each other), the simulator picks another position, so it never recombines across
an inversion. After 20 tries without finding positions in the same orientation, it raises an
error.

The first generation has a common ancestor, at time +inf, through which its genomes are
homologous (see {ref}`sec_tools_simulation`), so converting the result to a tree sequence needs
a finite time for it.

```{code-cell}
from giglib.tools.simulation.one_break_inversions import DTWF_one_break_no_rec_inversions_slow_sim

simulator = DTWF_one_break_no_rec_inversions_slow_sim()
gig = simulator.run(num_diploids=10, seq_lens=[100], gens=5, random_seed=1)
print(f"{len(gig.nodes)} nodes and {len(gig.iedges)} iedges")
print(f"As a tree sequence, this has {gig.to_tree_sequence(infinite_time=6).num_trees} trees")
```

```{eval-rst}
.. automodule:: giglib.tools.simulation.one_break_inversions
  :members:
```
