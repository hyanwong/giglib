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

(sec_tools_simulation_microsatellites_forward)=

# Microsatellites, forward in time

`DTWF_microsatellite_sim` is a forward-time simulator (see {ref}`sec_tools_simulation`) with
microsatellites whose numbers of repeats change ({issue}`202`). It is mainly a test harness
for the {ref}`homology tools <sec_tools_homology>`, rather than a realistic model: the changes
in length mean that the homology between two parent genomes is broken into many blocks, so a
crossover can only be placed in the right (allelic) place by joining the blocks into *chains*
(see {ref}`sec_design_homology`).

Its rules are:

- An expansion copies the last repeat of a microsatellite from the parent, so the copy's
  homology is recorded, as for slippage; a contraction deletes the last repeat.
- Each meiosis has one crossover, placed in a chain of homology between the parent genomes
  that spans at least `min_chain_length` positions, with gaps of at most `max_gap` between its blocks,
  and inside the centromere, if there is one, only at its own rate (below). A crossover can fall inside a microsatellite,
  where the parents' breaks can be at different repeats (an unequal crossover), changing the
  child's number of repeats. The simulator records where each genome's microsatellites are, so
  that slippage can choose which to change ({issue}`399` plans to find them from the graph
  instead).

```{code-cell}
from giglib.tools.simulation.microsatellites_forward import DTWF_microsatellite_sim

# Microsatellites at positions 20, 70 and 120, with repeats 2, 3 and 2 positions long,
# repeated 5, 4 and 6 times in the founders
loci = [(20, 2, 5), (70, 3, 4), (120, 2, 6)]
simulator = DTWF_microsatellite_sim(loci, mutation_rate=0.2, min_chain_length=100, max_gap=20)
gig = simulator.run(num_diploids=5, seq_lens=[200], gens=8, random_seed=3)
print("Genome lengths:", sorted({gig.sequence_length(u) for u in gig.sample_nodes().ids}))
```

Painting some genomes of the last generation by the founder (of the first generation) that each
part descends from ({func}`~giglib.tools.features.painted`), in a different colour for each
founder, with the microsatellites on top (in grey, outlined in black), on
{ref}`genome maps <sec_tools_viz>`, shows the crossovers in their ancestry, where the
colour changes. (In a small population, one founder's genome can spread to many of the genomes
in a region, where crossovers between them then don't change the colour.)

```{code-cell}
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from giglib.tools import viz
from giglib.tools.features import painted

founders = [u.id for u in gig.nodes if u.time == 8]  # the first generation
genomes = gig.sample_nodes(time=0).ids[:6]
paintings = {u: painted(gig, u, founders) for u in genomes}
# (colours for the founders from which any of these genomes descends: not all founders do)
ancestral = sorted({f for painting in paintings.values() for f in painting})
colours = viz.founder_colours(ancestral)
right = max(gig.sequence_length(u) for u in genomes)  # (the same scale for all)
fig, axes = plt.subplots(len(genomes), 1, figsize=(8, 3), sharex=True)
for u, ax in zip(genomes, axes):
    features = {**paintings[u], **viz.loci_features(simulator.loci, u)}
    last = ax is axes[-1]
    viz.plot_genome(
        gig.sequence_length(u),
        features,
        right=right,
        ax=ax,
        colours=colours,
        outline={"microsatellite"},
        legend=False,
        xaxis=last,
    )
    ax.set_ylabel(f"genome {u}", rotation=0, ha="right", va="center")
# Legends of the founders, and of the microsatellites (by the length of their repeat units)
handles = [Patch(color=colours[f], label=str(f)) for f in ancestral]
fig.legend(handles=handles, title="founder ID", loc="upper left", bbox_to_anchor=(0.92, 0.95), frameon=False)
units = sorted({int(unit) for unit in simulator.loci.unit_lengths})
handles = [
    Patch(facecolor=viz.unit_shade(unit), edgecolor="black", label=f"{unit} bp repeat") for unit in units
]
fig.legend(handles=handles, title="microsatellite", loc="upper left", bbox_to_anchor=(1.04, 0.95), frameon=False);
```

## A centromere

A centromere can also be given: a long array of repeat units, which has its own rate of
crossovers, relative to the rest of the genome (`centromere_recombination_rate`, 0 by default, so
no crossovers), and changes by several units at a time (a tandem duplication or a
deletion of a run of units), as a stand-in for the unequal exchange and gene conversion by which
real centromeric arrays evolve. In the founders, every unit is a copy of the same unit of their
common ancestor, so all the units are homologous to each other, and the homology between two
centromeres is a grid of records, one for each pair of units: the hardest case for finding
homology ({issue}`202`). The simulator tracks where the centromere is in each genome, which is
the same as defining it on the founders and inheriting it (see {ref}`sec_design_annotations`).

The centromere's rate is given in a recombination map on the unit that all its units trace to
(see {ref}`sec_design_recombination_maps`), and only matters through how crossovers are placed.
With a long array of homologous units, keep the default rate of zero unless crossovers in the
array are needed: a break in it is then never allowed, and choosing from all the allowed
crossovers (`sample_crossovers=False`) doesn't find the homology between its units. With a
non-zero rate, only sampling crossovers (the default) is practical for a long array, as all that
homology has to be found otherwise (in a test from identical founders, with 400 units at a rate of
0.1, about 130 s per generation, against 0.01 s by sampling).

```{code-cell}
# A centromere of 10 units of 10 positions, at positions 200-300 of genomes of 400
simulator = DTWF_microsatellite_sim(
    loci,
    mutation_rate=0.2,
    min_chain_length=100,
    max_gap=20,
    centromere=(200, 10, 10),
    centromere_rate=0.5,
    centromere_mean_units=3,
)
gig = simulator.run(num_diploids=5, seq_lens=[400], gens=8, random_seed=1)
# The centromere is the last locus in each genome
print("Centromere sizes (units):", sorted(simulator.loci[u][-1][2] for u in gig.sample_nodes().ids))
```

Drawing some of the genomes of the last generation (with {func}`giglib.tools.viz.plot_genome`),
from the one with the smallest centromere to the one with the largest, shows how their
centromeres and microsatellites have changed size, and so their lengths:

```{code-cell}
import matplotlib.pyplot as plt

from giglib.tools import viz
from giglib.tools.features import painted

last_generation = gig.sample_nodes().ids
by_centromere_size = sorted(last_generation, key=lambda u: simulator.loci[u][-1][2])
n = len(by_centromere_size)
genomes = [by_centromere_size[i] for i in (0, n // 3, 2 * n // 3, n - 1)]
right = max(gig.sequence_length(u) for u in genomes)  # (the same scale for all)
fig, axes = plt.subplots(len(genomes), 1, figsize=(8, 2.5), sharex=True)
for i, (u, ax) in enumerate(zip(genomes, axes)):
    features = viz.loci_features(simulator.loci, u)
    last = i == len(genomes) - 1
    viz.plot_genome(
        gig.sequence_length(u), features, right=right, ax=ax, outline={"microsatellite"}, legend=i == 0, xaxis=last
    )
    ax.set_ylabel(f"genome {u}", rotation=0, ha="right", va="center")
```

**Choosing the repeat unit.** Real centromeres are made of alpha-satellite monomers of about
171 bp, arranged in higher-order repeats (HORs) of several monomers (e.g. 12, so about 2 kb),
which are themselves repeated in tandem. Monomers within a HOR differ from each other by 20-40%,
but copies of a HOR by only a few per cent. The repeat unit can be either: the monomer
(`centromere=(position, 171, num_monomers)`), or the HOR (e.g. `centromere=(position, 2052,
num_hors)`), which then changes by whole HORs, as real arrays mostly do, but whose monomers aren't
homologous to each other. The fewer units that are identical copies of the same base unit, the
better: the homology between two arrays of such units has a record for each pair of units, so
grows as the square of their number, and using HORs rather than monomers divides it by the square
of the number of monomers in a HOR (144 for 12).

Better still is a more nested history, in which the units are copies of each other, through a
tree of duplications, rather than all direct copies of one base unit. Homology is found through
the first common ancestor of two positions ({meth}`~giglib.Tables.find_homology`), so with a
nested history, a unit's first common ancestor with the other array is usually its own recent
copy (or, between individuals, the same unit inherited from their common ancestor), giving a few
records per unit. When every unit is a direct copy of the same base unit, all the units meet at
once, in that unit, and every pair of them is homologous through it. From identical founders, the
centromere starts in this worst case, and develops a nested history as its units are duplicated
and deleted over the generations. Founders from a tree sequence (below) are much better: their
units first meet in their allelic ancestors, before reaching the shared base unit.

A population with realistic variation at its microsatellites, simulated backward in time with
msprime, can be continued with
{meth}`~giglib.tools.simulation.microsatellites_forward.DTWF_microsatellite_sim.run_from_tree_sequence`, rather
than starting from identical founders (see
{ref}`continuing forward in time <sec_tools_simulation_microsatellites_backward>`).

## Several chromosomes

A genome can have several chromosomes, given as `seq_lens`, with the microsatellites of each
given as a dict mapping the chromosome to its loci (a centromere, if any, is on chromosome 0).
Each chromosome is inherited independently, with a crossover of its own, so the chromosomes
assort independently. Every genome has the same loci, in order chromosome by chromosome, and
{attr}`Loci.chromosomes <giglib.tools.simulation.microsatellites_forward.Loci.chromosomes>`
gives the chromosome of each:

```{code-cell}
# Three chromosomes, with no microsatellites on chromosome 1
loci = {0: [(20, 2, 5), (70, 3, 4)], 2: [(30, 2, 6)]}
simulator = DTWF_microsatellite_sim(loci, mutation_rate=0.2, min_chain_length=50, max_gap=20)
gig = simulator.run(num_diploids=5, seq_lens=[200, 100, 150], gens=8, random_seed=1)
u = gig.sample_nodes().ids[0]
print("Chromosomes of a genome:", gig.tables.iedges.chromosomes_as_child(u))
print("The chromosome of each locus:", simulator.loci.chromosomes.tolist())
print("Its loci:", simulator.loci[u])
```

Simulating several chromosomes of the transposable element simulators, whose copies move
between chromosomes, is still to do ({issue}`469`).

```{eval-rst}
.. automodule:: giglib.tools.simulation.microsatellites_forward
  :members:
```
