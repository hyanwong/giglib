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
using {meth}`~giglib.Tables.find_homology` to find all the positions in the two parent genomes
that are homologous, and choosing one pair of them at random. If those positions are in
opposite orientations (i.e. in an inversion relative to each other), the simulator picks another
pair, so it never recombines across an inversion. After 20 tries without finding positions in the
same orientation, it raises an error.

This is the complete but slow way to place a crossover: every meiosis finds all the homology
between the two parents, which takes time proportional to the length of their genomes (and
grows as their ancestry does). It is kept as a reference: without structural variants, its
results are identical to those of a simple _tskit_ forward simulator (which the tests check).
There are much faster ways, which only look at the homology near a proposed break
({func}`~giglib.tools.recombination.sample_crossover`, used by the
{ref}`microsatellite simulator <sec_tools_simulation_microsatellites_forward>` with
`sample_crossovers=True`; see the {ref}`design note on finding homology <sec_design_finding_homology>`).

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

Painting some genomes of the last generation by the founder (of the first generation) that each
part descends from ({func}`~giglib.tools.genome_map.painted`), in a different colour for each
founder, on {ref}`genome maps <sec_tools_genome_map>`, shows the crossovers in their ancestry:
each genome is a mosaic of parts of several founders (compare
{ref}`no recombination <sec_tools_simulation_no_recombination>`, where each descends from one):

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

## An inversion

The simulator doesn't create inversions itself: it only avoids crossing over in them. Here, half
of the founders' genomes inherit positions 100 to 200 from their common ancestor in reverse
(by overriding {meth}`~giglib.tools.simulation.one_break_inversions.DTWF_one_break_no_rec_inversions_slow_sim.add_founder_iedges`),
so carry an inversion relative to the others:

```{code-cell}
class FoundersWithInversion(DTWF_one_break_no_rec_inversions_slow_sim):
    inversion = (100, 200)

    def add_founder_iedges(self, u, chromosome, length):
        if u % 2 == 0:  # (the founders are nodes 1, 2, ...: the common ancestor is node 0)
            super().add_founder_iedges(u, chromosome, length)
            return
        left, right = self.inversion
        # Three iedges from the common ancestor: the middle one is reversed (its parent
        # interval runs from right to left)
        for child_left, child_right, parent_left, parent_right in [
            (0, left, 0, left),
            (left, right, right, left),
            (right, length, right, length),
        ]:
            self.add_iedge_row(
                u,
                self.grand_mrca,
                child_left=child_left,
                child_right=child_right,
                parent_left=parent_left,
                parent_right=parent_right,
                child_chromosome=chromosome,
                parent_chromosome=chromosome,
            )


simulator = FoundersWithInversion()
gig = simulator.run(num_diploids=10, seq_lens=[300], gens=5, random_seed=1)
```

Each genome's inverted region is where its homology with the founders' common ancestor is
reversed, which {func}`~giglib.tools.genome_map.compared_with` finds. Drawn as a feature of each
genome on a {ref}`genome map <sec_tools_genome_map>`, it shows which genomes of the last
generation carry the inversion. They inherit it whole, as
crossovers are never placed in it between a genome that carries it and one that doesn't:

```{code-cell}
import matplotlib.pyplot as plt

from giglib.tools import genome_map


def inverted(u):
    # The regions of u that are reversed relative to the founders' common ancestor
    return {"inversion": genome_map.compared_with(gig, u, simulator.grand_mrca)["reversed"]}


# Four genomes of the last generation that carry the inversion, and four that don't
carriers = [u for u in gig.sample_nodes().ids if len(inverted(u)["inversion"][0]) > 0]
others = [u for u in gig.sample_nodes().ids if len(inverted(u)["inversion"][0]) == 0]
genomes = carriers[:4] + others[:4]
fig, axes = plt.subplots(len(genomes), 1, figsize=(8, 4), sharex=True)
for i, (u, ax) in enumerate(zip(genomes, axes)):
    genome_map.plot_genome(gig.sequence_length(u), inverted(u), ax=ax, legend=i == 0, colours={"inversion": "C3"})
    ax.set_ylabel(f"genome {u}", rotation=0, ha="right", va="center")
    ax.label_outer()
```

```{eval-rst}
.. automodule:: giglib.tools.simulation.one_break_inversions
  :members:
```
