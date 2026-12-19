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

(sec_tools_simulation_microsatellites_backward)=

# Microsatellites, backward in time

`sim_microsatellites_backward` simulates microsatellites backward in time ({issue}`202`),
which is much faster than {ref}`forward in time <sec_tools_simulation_microsatellites_forward>`.
Changes in the length of a microsatellite don't affect where crossovers can happen, so the
genealogy doesn't depend on them: it is simulated with msprime, and the microsatellites are
then laid on top of it, using msprime's stepwise mutation model. The
{ref}`indels tool <sec_tools_indels>` then turns the changes in the number of repeats
into changes in the coordinates of the genomes. The genealogy doesn't record which repeat
was copied when one was gained (as the forward-time simulator does), so all the repeats of a
microsatellite are taken to be copies of a single unit, in an extra node at time +inf (its
*microsatellite repeat ancestor*): they are all homologous to each other, but not to the units of
other microsatellites.

This needs msprime, which is not a requirement of _giglib_ itself.

```{code-cell}
from giglib.tools.simulation.microsatellites_backward import sim_microsatellites_backward

# Microsatellites at positions 200, 500 and 800 of a 1000-position sequence
loci = [(200, "AT"), (500, "CAG"), (800, "GATA")]
gig = sim_microsatellites_backward(
    10, 1000, loci,
    max_units=10, population_size=1e4, recombination_rate=1e-8, mutation_rate=1e-4,
    random_seed=1,
)
print("Genome lengths:", sorted({gig.sequence_length(u) for u in gig.sample_nodes().ids}))
# The known bases of a genome are its microsatellites (other positions are unknown, N)
print("Known bases of genome 0:", gig.haplotype(0).replace("N", ""))
```

## Continuing forward in time

A backward simulation gives a population with realistic variation at its microsatellites (and
the ancestry that goes with it), which a forward simulation can continue, with
{meth}`~giglib.tools.simulation.microsatellites_forward.DTWF_microsatellite_sim.run_from_tree_sequence`, rather
than starting from identical founders. It starts from the tree sequence that msprime simulates
(from {func}`~giglib.tools.simulation.microsatellites_backward.microsatellites_tree_sequence`),
given the microsatellites' positions and motifs (or just the lengths of their repeat units), and
converts it itself:

```{code-cell}
from giglib.tools.simulation.microsatellites_backward import microsatellites_tree_sequence
from giglib.tools.simulation.microsatellites_forward import DTWF_microsatellite_sim

ts = microsatellites_tree_sequence(
    10, 1000, loci,
    max_units=10, population_size=1e4, recombination_rate=1e-8, mutation_rate=1e-4,
    random_seed=1,
)
forward = DTWF_microsatellite_sim([], mutation_rate=0.1, min_chain_length=100, max_gap=40)
continued = forward.run_from_tree_sequence(ts, dict(loci), 20, random_seed=1)
print("After 20 more generations, genome lengths:",
      sorted({continued.sequence_length(u) for u in continued.sample_nodes().ids}))
```

Drawn with {func}`giglib.tools.viz.plot_genome`, a few of the resulting genomes show their
microsatellites' different sizes:

```{code-cell}
import matplotlib.pyplot as plt

from giglib.tools import viz

genomes = continued.sample_nodes().ids[:4]  # (of the last generation)
right = max(continued.sequence_length(u) for u in genomes)  # (the same scale for all)
fig, axes = plt.subplots(len(genomes), 1, figsize=(8, 2.5), sharex=True)
for i, (u, ax) in enumerate(zip(genomes, axes)):
    features = viz.loci_features(forward.loci, u)
    last = i == len(genomes) - 1
    viz.plot_genome(
        continued.sequence_length(u), features, right=right, ax=ax, outline={"microsatellite"}, legend=i == 0, xaxis=last
    )
    ax.set_ylabel(f"genome {u}", rotation=0, ha="right", va="center")
```

A centromere given to the forward simulator, as `(position, unit_length, num_units)`, is then
at that position of the tree sequence: a single position, so msprime has, in effect, no
recombination across it, and every founder has the same array of `num_units` units, all copies of
one unit of its own repeat ancestor. The arrays then change in the forward generations, as from
identical founders (see {ref}`sec_tools_simulation_microsatellites_forward`).

To run several forward simulations from the same founders, or to continue one later (e.g.
after simplifying it), the GIG can be continued with
{meth}`~giglib.tools.simulation.microsatellites_forward.DTWF_microsatellite_sim.run_from_graph`,
which works out where each founder's microsatellites are from the GIG alone (see
{func}`~giglib.tools.simulation.microsatellites_forward.microsatellite_loci`), or can be given them
(from {attr}`~giglib.tools.simulation.microsatellites_forward.DTWF_microsatellite_sim.loci`).

The tree sequence can have other indels too (as sites whose alleles have gaps, see
{ref}`sec_tools_indels`), e.g. small indels added with
{func}`~giglib.tools.simulation.indels_backward.add_indels`. The conversion is {func}`giglib.tools.indels.from_tree_sequence`, with
its `microsatellites` option, which can also be used directly, e.g. with msprime's other
microsatellite mutation models (`msprime.TPM` or `msprime.EL2`).

```{eval-rst}
.. automodule:: giglib.tools.simulation.microsatellites_backward
  :members:
```
