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

(sec_tools_simulation_no_recombination)=

# No recombination

`DTWF_no_recombination_sim` is the simplest forward-time simulator (see
{ref}`sec_tools_simulation`). Each child genome inherits each chromosome whole, from one of
its two parent genomes, chosen at random. With no recombination and no structural variation,
the result is a set of trees, one for each chromosome.

```{code-cell}
from giglib.tools.simulation.no_recombination import DTWF_no_recombination_sim

simulator = DTWF_no_recombination_sim()
gig = simulator.run(num_diploids=10, seq_lens=[100], gens=5, random_seed=1)
print(f"{len(gig.nodes)} nodes and {len(gig.iedges)} iedges")
```

Painting some genomes of the last generation by the founder (of the first generation) that each
part descends from ({func}`~giglib.tools.genome_map.painted`), in a different colour for each
founder, on {ref}`genome maps <sec_tools_genome_map>`, shows that each genome descends whole
from a single founder:

```{code-cell}
import matplotlib.pyplot as plt

from giglib.tools import genome_map

founders = [u.id for u in gig.nodes if u.time == 5]  # the first generation
colours = dict(zip(founders, plt.cm.tab20.colors * 2))
genomes = gig.sample_nodes(time=0).ids[:6]
fig, axes = plt.subplots(len(genomes), 1, figsize=(8, 3), sharex=True)
for u, ax in zip(genomes, axes):
    features = genome_map.painted(gig, u, founders)
    genome_map.plot_genome(gig.sequence_length(u), features, ax=ax, colours=colours, legend=False)
    ax.set_ylabel(f"genome {u}", rotation=0, ha="right", va="center")
    ax.label_outer()
```

```{eval-rst}
.. automodule:: giglib.tools.simulation.no_recombination
  :members:
```
