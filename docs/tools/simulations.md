(sec_tools_simulation)=

# Simulations

The `giglib.tools.simulation` package has some simple simulators, which produce GIGs. They are used in the tests, and are a starting point for simulating
structural variants (see {ref}`sec_usage_simulations`). Each simulator has a page of its own:

- {ref}`sec_tools_simulation_no_recombination`: forward in time, with no recombination.
- {ref}`sec_tools_simulation_one_break`: forward in time, with one crossover per meiosis,
  avoiding inverted regions.
- {ref}`sec_tools_simulation_microsatellites_forward`: forward in time, with microsatellites
  (and optionally a centromere), and crossovers placed using chains of homology.
- {ref}`sec_tools_simulation_microsatellites_backward`: backward in time, laying
  microsatellites on a genealogy simulated with msprime.
- {ref}`sec_tools_simulation_indels_backward`: backward in time, laying small insertions and
  deletions on a genealogy simulated with msprime.
- {ref}`sec_tools_simulation_single_origin`: forward in time, growing genomes from a
  single base pair by tandem duplication and deletion, optionally with selection on genome
  length, and crossovers placed by homology. It records each child's events, so is useful for
  checking algorithms against the true history.

The rules a simulator uses (e.g. where crossovers can happen, between which copies of a
duplicated region) are its own *policy*, built on the *mechanism* provided by _giglib_ (see
the {ref}`homology design note <sec_design_homology>`). Each simulator's page says which rules it uses.

Code shared by several simulators is described on this page, below.

## Forward-time simulators

Most of the forward-time simulators are discrete-time Wright-Fisher models of a diploid
population, based on the _tskit_
[forward-time simulation tutorial](https://tskit.dev/tutorials/forward_sims.html). Each is a
subclass of `DTWF_simulator`, which builds the population one generation at a time, and adds
iedges from each child genome to its parent genomes as it goes. Subclasses decide how a child
inherits from its parents, by overriding `add_inheritance_paths()`. The
{ref}`single-origin simulator <sec_tools_simulation_single_origin>` is different: a haploid
Wright-Fisher model, written as a single function.

As _giglib_ is reference-free, genomes are only homologous where they share ancestry. So that
the founders (the first generation) are homologous, the simulators with recombination give them
a common ancestor, the *grand MRCA*, from which each founder inherits its whole genome. Its age is
unknown, so it is at time +inf, and it is kept in the output, so that the founders are homologous
in the result, as during the simulation (see {issue}`292`). Converting the result to a tree
sequence therefore needs a finite time for it (e.g.
`gig.to_tree_sequence(infinite_time=...)`). A simulation continued from an existing population
(e.g. with `run_from_tree_sequence()` in the
{ref}`microsatellite simulator <sec_tools_simulation_microsatellites_forward>`) uses the
population's real ancestry instead.

```{eval-rst}
.. automodule:: giglib.tools.simulation

.. automodule:: giglib.tools.simulation.dtwf
  :members:
```

## Backward-time simulators

Changes in the length of genomes, such as indels, don't affect where crossovers can happen
(as long as homology is chained across small gaps, see the {ref}`homology design note <sec_design_homology>`), so the
genealogy doesn't depend on them ({issue}`93`). So a GIG with indels can be simulated much
faster backward in time: simulate the genealogy, e.g. with msprime, add the indels as
mutations, and convert the resulting tree sequence with the
{ref}`indels tool <sec_tools_indels>`. This only gives changes that fit in a multiple
sequence alignment (substitutions, insertions and deletions, including changes in the
number of repeats at microsatellites). The
{ref}`microsatellite simulator <sec_tools_simulation_microsatellites_backward>` works this way,
as does the {ref}`indels simulator <sec_tools_simulation_indels_backward>`, which can add small
indels to its output.

Other structural variants (e.g. inversions, duplications, copies of TEs) can also be laid on a
backward genealogy, if crossovers never happen within or next to them, so that they don't affect
the genealogy, as in [MSpangepop](https://github.com/inrae/MSpangepop) (see
{ref}`sec_design_recombination_colinear`). Interactions between structural variants and
recombination, such as unequal crossing-over, or the suppression of crossovers within heterozygous
inversions, need the forward-time simulators.
