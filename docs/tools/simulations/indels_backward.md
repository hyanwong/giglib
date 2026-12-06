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

(sec_tools_simulation_indels_backward)=

# Small indels, backward in time

`add_indels` lays small insertions and deletions on a genealogy simulated with msprime
({issue}`216`), as sites whose alleles have gaps, so that the
{ref}`indels tool <sec_tools_indels>` can convert the result to a GIG. Like changes in the
length of microsatellites, small indels don't affect where crossovers can happen, so the
genealogy doesn't depend on them. Indels are placed like SNPs, at a rate per position per
generation, with lengths from a power law (by default with a mean of about 3.6, and capped
at 50: longer ones are structural variants). The bases of a genome outside its
microsatellites are unknown (`N`), as are inserted bases.

This needs msprime, which is not a requirement of _giglib_ itself.

```{code-cell}
import msprime
from giglib.tools import indels
from giglib.tools.simulation.indels_backward import add_indels

ts = msprime.sim_ancestry(
    10, sequence_length=10_000, population_size=1e4, recombination_rate=1e-8, random_seed=1
)
ts = add_indels(ts, 1e-7, random_seed=1)  # a high rate, for illustration
print("Indels (as sites):", ts.num_sites)
gig = indels.from_tree_sequence(ts)
print("Genome lengths:", sorted({gig.sequence_length(u) for u in gig.sample_nodes().ids}))
```

Drawing each genome's material that one of them (the first) doesn't have, found from their
homology with {func}`~giglib.tools.features.compared_with`, on
{ref}`genome maps <sec_tools_viz>`, shows where the indels are: insertions in a genome,
or deletions in the first, since their common ancestor. (A deletion in a genome, or an insertion
in the first, is a point in the genome's coordinates, so isn't drawn.)

```{code-cell}
import matplotlib.pyplot as plt

from giglib.tools import viz
from giglib.tools.features import compared_with

first, *others = gig.sample_nodes().ids[:6]
right = max(gig.sequence_length(u) for u in others)  # (the same scale for all)
fig, axes = plt.subplots(len(others), 1, figsize=(8, 3), sharex=True)
for i, (u, ax) in enumerate(zip(others, axes)):
    kind = f"not in genome {first}"
    features = {kind: compared_with(gig, u, first)["unmatched"]}
    last = i == len(others) - 1
    # (drawn as marks, extending above and below the bar, as most are narrower than a pixel)
    viz.plot_genome(
        gig.sequence_length(u), features, right=right, ax=ax, marks={kind}, legend=i == 0, xaxis=last
    )
    ax.set_ylabel(f"genome {u}", rotation=0, ha="right", va="center")
```

Indels can be added to a tree sequence with microsatellites (from
{func}`~giglib.tools.simulation.microsatellites_backward.microsatellites_tree_sequence`): they
avoid its existing sites, so the result can be converted with the `microsatellites` option, or
continued forward in time (see {ref}`sec_tools_simulation_microsatellites_backward`). Give
`add_indels` the same `microsatellites`, so that each counts as a single position (rather than
the length of its alleles, which are numbers of repeats).

```{eval-rst}
.. automodule:: giglib.tools.simulation.indels_backward
  :members:
```
