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

Here, genomes have two chromosomes, of 5000 and 8000 positions:

```{code-cell}
from giglib.tools.simulation.no_recombination import DTWF_no_recombination_sim

simulator = DTWF_no_recombination_sim()
gig = simulator.run(num_diploids=4, seq_lens=[5000, 8000], gens=5, random_seed=1)
print(f"{len(gig.nodes)} nodes and {len(gig.iedges)} iedges")
```

As there is no structural variation, each chromosome can be converted to a tree sequence
(with {meth}`~giglib.Graph.to_tree_sequences`, one for each chromosome), and drawn. As there
is no recombination, each is a single tree (shown here simplified to the genomes of the last
generation, labelled with their IDs in the GIG). The founders have no common ancestor, so a
genome that descends from a different founder from the others is a separate root:

```{code-cell}
from IPython.display import SVG, display

last_generation = gig.sample_nodes(time=0).ids
labels = {i: str(u) for i, u in enumerate(last_generation)}  # (simplifying renumbers them)
for chromosome, ts in enumerate(gig.to_tree_sequences()):
    ts = ts.simplify(last_generation)
    svg = ts.draw_svg(title=f"Chromosome {chromosome}", size=(500, 250), y_axis=True, node_labels=labels)
    display(SVG(svg))
```

Painting the genomes of the last generation by the founder (of the first generation) that each
part descends from ({func}`~giglib.tools.genome_map.painted`), in a different colour for each
founder, on {ref}`genome maps <sec_tools_genome_map>`, shows the same: each chromosome descends
whole from a single founder, and the two chromosomes of a genome can descend from different
founders, as each is inherited separately:

```{code-cell}
import matplotlib.pyplot as plt

from giglib.tools import genome_map

founders = [u.id for u in gig.nodes if u.time == 5]  # the first generation
colours = dict(zip(founders, plt.cm.tab20.colors))
fig, axes = plt.subplots(len(last_generation), 2, figsize=(9, 3.5), sharex="col")
for u, row in zip(last_generation, axes):
    for chromosome, ax in enumerate(row):
        features = genome_map.painted(gig, u, founders, chromosome=chromosome)
        length = gig.sequence_length(u, chromosome=chromosome)
        genome_map.plot_genome(length, features, ax=ax, colours=colours, legend=False)
        ax.label_outer()
    row[0].set_ylabel(f"genome {u}", rotation=0, ha="right", va="center")
axes[0, 0].set_title("Chromosome 0")
axes[0, 1].set_title("Chromosome 1")
fig.tight_layout()
```

```{eval-rst}
.. automodule:: giglib.tools.simulation.no_recombination
  :members:
```
