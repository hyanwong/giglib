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

(sec_tools_viz)=

# Visualisation

The `giglib.tools.viz` module draws genomes and their homology (see the {ref}`visualisation design
note <sec_design_visualisation>`): the homology between two genomes, as a homology plot (akin to a
dot plot, but of homology by descent rather than sequence similarity:
{func}`~giglib.tools.viz.plot_homology`) or a matrix
({func}`~giglib.tools.viz.plot_homology_matrix`), for which see the examples in the {ref}`homology
design note <sec_design_homology>`; and *genome maps*, below. Like the rest of `giglib.tools`, it
is experimental, and it needs matplotlib, which _giglib_ itself doesn't.

## Genome maps

A *genome map* is a genome drawn as a bar, with its *features* (what is annotated on it, e.g.
its microsatellites and centromere) at their positions along it. The features are given as a
mapping from each kind of feature to the starts and ends of its intervals, so any kind can be
drawn; {func}`~giglib.tools.viz.loci_features` gives those of a genome in a simulation with
microsatellites, and {ref}`giglib.tools.features <sec_tools_features>` those found from homology:
{func}`~giglib.tools.features.compared_with` those found from a
genome's homology with another (where it is reversed, as in an inversion, or missing, as
at an indel: see the examples for {ref}`inversions <sec_tools_simulation_one_break>` and
{ref}`small indels <sec_tools_simulation_indels_backward>`). {func}`~giglib.tools.features.painted`
paints a genome by the founder each part descends from (see the examples with
{ref}`no recombination <sec_tools_simulation_no_recombination>` and
{ref}`one crossover <sec_tools_simulation_one_break>`). {func}`~giglib.tools.viz.plot_genomes`
draws several genomes one above another, with bands joining their homologous segments, which
cross over where one is reversed relative to the other (see the example of an
{ref}`inversion <sec_tools_simulation_one_break>`); they are aligned at their left ends, or with
`align`, at their centres or right ends (e.g. for genomes of very different lengths).
{func}`~giglib.tools.viz.plot_inheritance` draws genomes in rows, e.g. a small pedigree, with a
band for each iedge joining a child to its parent (see the {ref}`example <sec_examples_homology>`
of finding homology).

Here is a genome after 10 generations of a {ref}`forward simulation with microsatellites
<sec_tools_simulation_microsatellites_forward>`, from founders simulated by msprime, with 100
microsatellites at random positions, and a centromere of 300 repeat units (of 171 positions) in
the middle. All the features are drawn, and `left` and `right` choose the part shown, so the
lower panel zooms in on the centromere (and an interactive plot, e.g. with `%matplotlib widget`
in Jupyter, can be zoomed and panned). The genome is white, and its repeat arrays are shades of
grey: each microsatellite is a band across the genome, as wide as it is long, darker for longer
repeat units, and the centromere is the darkest, and narrower, like a constriction; in the upper
panel the microsatellites are all much narrower than a pixel, so all are drawn as lines of the
same width, and their lengths only show when zoomed in:

```{code-cell}
import matplotlib.pyplot as plt
import numpy as np

from giglib.tools import viz
from giglib.tools.simulation.microsatellites_backward import microsatellites_tree_sequence
from giglib.tools.simulation.microsatellites_forward import DTWF_microsatellite_sim

length = 500_000
rng = np.random.default_rng(1)
positions = sorted(rng.choice(np.arange(1050, length, 100), size=100, replace=False).tolist())
loci = [(x, str(rng.choice(["AC", "AT", "CAG", "GATA"]))) for x in positions]
ts = microsatellites_tree_sequence(
    10, length, loci, max_units=20, population_size=1e4,
    recombination_rate=1e-8, mutation_rate=1e-4, random_seed=1,
)
sim = DTWF_microsatellite_sim(
    [], mutation_rate=0.01, min_chain_length=20_000, max_gap=100, sample_crossovers=True,
    centromere=(250_500, 171, 300), centromere_rate=0.5, centromere_mean_units=5,
)
gig = sim.run_from_tree_sequence(ts, dict(loci), 10, random_seed=1)

u = gig.sample_nodes().ids[0]  # a genome of the last generation
features = viz.loci_features(sim.loci, u)
fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 3.5))
viz.plot_genome(gig.sequence_length(u), features, ax=top)
viz.plot_genome(gig.sequence_length(u), features, left=230_000, right=320_000, ax=bottom, legend=False)
top.indicate_inset_zoom(bottom, edgecolor="black")
fig.tight_layout()
```

```{eval-rst}
.. automodule:: giglib.tools.viz
  :members:
```
