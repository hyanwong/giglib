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

```{eval-rst}
.. automodule:: giglib.tools.simulation.no_recombination
  :members:
```
