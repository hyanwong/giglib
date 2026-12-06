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

Here, genomes have two chromosomes, of length 8000 and 5000 bp, and the founder genomes are
given node IDs of 0 .. 7:

```{code-cell}
from giglib.tools.simulation.no_recombination import DTWF_no_recombination_sim

simulator = DTWF_no_recombination_sim()
gig = simulator.run(num_diploids=4, seq_lens=[8000, 5000], gens=5, random_seed=1)
print(f"{len(gig.nodes)} nodes and {len(gig.iedges)} iedges")
```

As there is no structural variation, each chromosome can be converted to a tree sequence, and
drawn. They are simplified to the genomes of the last generation (labelled with their IDs in the
GIG), keeping the founders at the roots, each in its own colour. The founders have no common
ancestor, so a genome that descends from a different founder from the others has a separate
root, and as there is no recombination within a chromosome, each chromosome only has one tree:

```{code-cell}
:tags: [hide-input]

from IPython.display import SVG, display
from matplotlib.colors import to_hex

from giglib.tools import viz
from giglib.tools.features import painted

last_generation = gig.sample_nodes(time=0).ids
founders = [u.id for u in gig.nodes if u.time == 5]  # the first generation
# Paint each chromosome of each genome by founder (drawn below), and give colours to the
# founders from which any of them descends (not all founders do)
paintings = {
    (u, chromosome): painted(gig, u, founders, chromosome=chromosome)
    for u in last_generation
    for chromosome in (0, 1)
}
ancestral = sorted({f for painting in paintings.values() for f in painting})
colours = viz.founder_colours(ancestral)
drawings = []  # for each chromosome, its simplified tree sequence and how to draw it
for chromosome, ts in enumerate(gig.to_tree_sequences()):
    ts, node_map = ts.simplify(last_generation, keep_input_roots=True, map_nodes=True)
    # (simplifying renumbers the nodes: label the genomes and founders with their IDs in the
    # GIG, and colour the founders)
    kept_founders = [f for f in founders if node_map[f] != -1]
    labels = {int(node_map[u]): str(u) for u in [*last_generation, *kept_founders]}
    # (the trees are drawn in one SVG, so each one's style is limited to it by its ID)
    svg_id = f"no_recombination_chromosome_{chromosome}"
    style = "".join(f"#{svg_id} .n{node_map[f]} > .sym {{fill: {to_hex(colours[f])}}}" for f in kept_founders)
    width = 600 * ts.sequence_length / 8000  # (in proportion to the chromosome's length)
    title = f"Chromosome {chromosome} ({int(ts.sequence_length)} bp)"
    kwargs = dict(title=title, size=(width, 250), y_axis=chromosome == 0, node_labels=labels)
    drawings.append((ts, width, dict(**kwargs, style=style, root_svg_attributes={"id": svg_id})))

# Side by side, in one SVG (which scales to fit the page, with its viewBox): each tree in its
# own SVG, moved to the right of the ones before
width = sum(width for _, width, _ in drawings)
trees, x = [], 0
for ts, tree_width, kwargs in drawings:
    trees.append(f'<g transform="translate({x}, 0)">{ts.draw_svg(**kwargs)}</g>')
    x += tree_width
svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="250" viewBox="0 0 {width} 250">'
display(SVG(svg + "".join(trees) + "</svg>"))
```

Painting the genomes of the last generation by the founder that each part descends from
({func}`~giglib.tools.features.painted`), in the founders' colours, on {ref}`genome maps
<sec_tools_viz>`, shows the same: each chromosome descends whole from a single founder
(the root of its tree), and the two chromosomes of a genome can descend from different founders,
as each is inherited separately:

```{code-cell}
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# (the widths of the columns are in proportion to the chromosomes' lengths)
fig, axes = plt.subplots(len(last_generation), 2, figsize=(9, 3.5), sharex="col", width_ratios=[8000, 5000])
for u, row in zip(last_generation, axes):
    for chromosome, ax in enumerate(row):
        length = gig.sequence_length(u, chromosome=chromosome)
        last = u == last_generation[-1]
        viz.plot_genome(length, paintings[u, chromosome], ax=ax, colours=colours, legend=False, xaxis=last)
    row[0].set_ylabel(f"genome {u}", rotation=0, ha="right", va="center")
axes[0, 0].set_title("Chromosome 0")
axes[0, 1].set_title("Chromosome 1")
fig.tight_layout()
handles = [Patch(color=colours[f], label=str(f)) for f in ancestral]
fig.legend(handles=handles, title="founder ID", loc="center left", bbox_to_anchor=(1, 0.5), frameon=False);
```

```{eval-rst}
.. automodule:: giglib.tools.simulation.no_recombination
  :members:
```
