(sec_tools_simulation)=

# Simulations

```{eval-rst}
.. py:module:: giglib.tools.simulation
```

The experimental `giglib.tools.simulation` package has some simple simulators that record their
genealogies as GIGs. They are used in the tests, and are a starting point for simulating
structural variants. Each simulator has a page of its own:

- {ref}`sec_tools_simulation_no_recombination`: forward in time, with no recombination.
- {ref}`sec_tools_simulation_one_break`: forward in time, with one crossover per meiosis,
  avoiding inverted regions.
- {ref}`sec_tools_simulation_microsatellites_forward`: forward in time, with microsatellites
  (and optionally a centromere), and crossovers placed using chains of homology.
- {ref}`sec_tools_simulation_transposable_elements`: forward in time, with copies of a
  transposable element that copy themselves while none of their positions is mutated.
- {ref}`sec_tools_simulation_transposable_elements_marks`: as above, but a copy that dies stays
  dead, and each death is recorded in the GIG as a mark.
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
the {ref}`homology design note <sec_design_homology>`). Each simulator's page says which rules
it uses.

This page describes what the forward-time simulators have in common, and why some variation
can be simulated backward in time instead. It then describes what limits a realistic
simulation, and how to start one from a realistic population.

## Forward-time simulators

Most of the forward-time simulators are discrete-time Wright-Fisher models of a diploid
population, based on the _tskit_
[forward-time simulation tutorial](https://tskit.dev/tutorials/forward_sims.html). Each is a
subclass of `DTWF_simulator`, which builds the population one generation at a time, in two
phases: it plans how each child genome inherits from its parent's genomes, only reading the
tables, and then adds the planned iedges. So the plans of a generation's children don't depend on
each other, and could be made in parallel (see "What remains" in {ref}`sec_design_performance`).
Subclasses decide how a child inherits from its parents, by overriding `plan_inheritance()`. The
{ref}`single-origin simulator <sec_tools_simulation_single_origin>` is different: a haploid
Wright-Fisher model, written as a single function.

```{eval-rst}
.. automodule:: giglib.tools.simulation.dtwf
  :members:
```

### Homology roots

As _giglib_ is reference-free, genomes are only homologous where they share ancestry. So that
the founders (the first generation) are homologous, the simulators with recombination give them
a common ancestor, the *default homology root*, from which each founder inherits its genome
(`sim.default_homology_root`; called the "grand MRCA" before). Its age is unknown, so it is at
time +inf, and it is kept in the output, so that the founders are homologous in the result, as
during the simulation (see {issue}`292`). Converting the result to a tree sequence therefore
needs a finite time for it (e.g. `gig.to_tree_sequence(infinite_time=...)`). A simulation
continued from an existing population (e.g. with `run_from_tree_sequence()` in the
{ref}`microsatellite simulator <sec_tools_simulation_microsatellites_forward>`) uses the
population's real ancestry instead.

A *homology root* is any such node at time +inf, whose job is to give sequences a shared origin,
so that they are homologous. The default one stands in for the founders' unknown ancestry, and
could be replaced by a simulated one (e.g. from msprime) after the simulation. Others are real
ancestors of particular sequences, and would be kept: e.g. in the
{ref}`TE simulator <sec_tools_simulation_transposable_elements>`, the founders' copies of a
transposable element come from the family's node of origin, and only the rest of their genomes from
the default homology root (through one founder genome, which all the founders inherit from).

### Crossovers in chains of homology

Simulators that place crossovers in chains of homology, such as the
{ref}`microsatellite simulator <sec_tools_simulation_microsatellites_forward>`, share a base class,
which places the crossovers (with rates from any map nodes) and builds each child's genome as a
list of segments of its parents' genomes, for the subclass to change with its own mutations:

```{eval-rst}
.. automodule:: giglib.tools.simulation.crossovers
  :members:
```

## Backward-time simulators

Changes in the length of genomes, such as indels, don't affect where crossovers can happen (as
long as homology is chained across small gaps, see the
{ref}`homology design note <sec_design_homology>`), so the genealogy doesn't depend on them
({issue}`93`). So a GIG with indels can be simulated much faster backward in time: simulate the
genealogy, e.g. with msprime, add the indels as mutations, and convert the resulting tree
sequence with the {ref}`indels tool <sec_tools_indels>`. This only gives changes that fit in a
multiple sequence alignment (substitutions, insertions and deletions, including changes in the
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

(sec_tools_simulation_realistic)=

## Realistic simulations

The simulators here are small, but are meant to lead to simulations of whole chromosomes in
realistic populations. Two things matter most for that: which features of a genome need to be
tracked as it runs, and where the simulation starts.

(sec_tools_simulation_constraints)=

### What limits a realistic simulation

Most of a genome needs no special treatment: it is inherited through iedges, and simplification
keeps the graph small. The real constraint is features that are both **numerous and scattered**,
and that have **a process of their own which needs to know where each copy is**, in every genome.
Microsatellites are the main example: tens of thousands per chromosome, each slipping at its own
rate, which can depend on its number of units. Keeping track of every one in every genome, as the
{ref}`microsatellite simulator <sec_tools_simulation_microsatellites_forward>` does, takes memory
in proportion to loci × genomes: about 8 GB for 10,000 diploids with 25,000 microsatellites on a
50 Mb chromosome (see the {ref}`simulators design note <sec_design_simulators>`, which also
describes how a simulation could be saved and resumed without saving them).

Different kinds of feature can be handled in different ways:

- **Numerous, scattered and atomic** features, such as microsatellites, can be added *after* the
  forward simulation if tracking them takes too much memory, as long as their changes in length
  don't affect recombination, selection or other mutations. Their positions needn't even be
  chosen until then: place each one in the founders, and lay its changes on the final,
  simplified graph, in a single pass down the genealogy from the founders. Genomes during the
  simulation then lack the changes in length, but these can be converted into real insertions
  and deletions at the end, giving the correct lengths. This is how the backward-time
  simulators work (above), and how variation can be added after a forward simulation from
  identical founders (below), but only while genomes are colinear: doing it after structural
  variants in a forward simulation needs a tool that doesn't exist yet ({issue}`399`).
- **Numerous but mostly inactive** features, such as transposable elements (Alu elements are
  about 10% of the human genome, and LTR retrotransposons most of the maize genome), need little
  tracking: inactive copies are just sequence in the graph. Only the few copies that can still
  transpose need to be known, either by keeping a record of them in each genome, or by tracing
  down from each one's origin every generation. Both give the same result, so the choice is
  between memory and time.
- **Few, localised** features, such as centromeres, rDNA arrays and large satellite arrays, can
  be tracked explicitly, as there are only a few per genome, with their own recombination rates
  given by {ref}`map nodes <sec_design_recombination_map_nodes>`. Their many identical repeat
  units make homology costly to find, so keep their rate at zero where possible, and see the
  {ref}`microsatellite simulator <sec_tools_simulation_microsatellites_forward>` for advice on
  choosing their repeat unit.

(sec_tools_simulation_realistic_start)=

### Starting from a realistic population, and simplifying

A forward simulation started from identical founders needs a long burn-in to reach realistic
levels of variation. There are two ways to avoid it, and a third starting point for testing:

1. **Simulate forward from identical founders, and add the history afterwards** (as is usual with
   _tskit_, e.g. with SLiM): the founders are trivially homologous, as they share all their
   coordinates, so their common ancestor can later be replaced by a history simulated backward
   with msprime (*recapitation*), and neutral variation, such as microsatellites and small
   indels, laid on the whole genealogy (e.g. with msprime, and with
   {func}`~giglib.tools.simulation.indels_backward.add_indels`), then converted with
   {func}`giglib.tools.indels.from_tree_sequence`. This is cheap, but it only works for variation
   that doesn't affect the genealogy (crossovers mustn't fall within it, or depend on it), and
   laying indels this way needs the result to be colinear (a tree sequence), so not after
   inversions, duplications or transpositions in the forward simulation. And as the forward
   simulation never sees founders that differ, it is no use for testing how homology is found
   between genomes whose coordinates differ.

   **Recapitation has to leave the other +inf nodes alone.** A simulation can have several roots
   at time +inf: the default homology root, which stands in for the founders' history, and the
   anchors of repeated material, such as a centromere's repeat ancestor or a transposable
   element's node of origin (see {ref}`sec_design_simulators_tes`), which are not stand-ins and
   must stay. So recapitation replaces the founders' iedges to the *default homology root* only,
   at the same coordinates, leaving the other roots and their material untouched. A tool for it
   would therefore take the ID of the root to replace, rather than guess which +inf node is the
   stand-in. Where crossover rates come from map nodes
   ({ref}`sec_design_recombination_map_nodes`), the new roots from msprime are flagged as map
   nodes with no map, so that lineages ending there take the default rate, as the default
   homology root did. This is not yet implemented.
2. **Start from founders with an msprime-generated history** (e.g. with
   `run_from_tree_sequence()` in the
   {ref}`microsatellite simulator <sec_tools_simulation_microsatellites_forward>`), with their
   variation: the forward simulation then places crossovers between genomes whose coordinates
   differ, as in real populations. The founders' history is what makes them homologous, so it is
   needed throughout, and can't be added afterwards. But it doesn't change, so there is no need to
   trace through it again at every simplification: use *restricted simplification*, with a
   `horizon` at the founders' time (see {meth}`~giglib.Tables.simplify`, and
   {ref}`sec_design_simplification_horizon`), which keeps everything at or above the horizon
   unchanged, and only simplifies the generations simulated since. If the founders are at time
   0, and the forward generations at negative times, the horizon is 0 throughout; otherwise it
   moves back as the times of existing nodes are increased. As restricted simplification never
   trims the founders' history, also simplify fully (without a horizon) from time to time, and at
   the end. The forward simulators here do both, given `simplify_interval` (restricted) and
   `full_simplify_interval` (see {class}`~giglib.tools.simulation.dtwf.DTWF_simulator`). How
   often to do each depends on the population size, genome length, demography and so on, so
   there is no single right answer (as with SLiM), but some measurements give starting points
   (from founders with an msprime-generated history, with `evaluation/simplify_intervals.py` and
   `evaluation/horizon_schedule.py`):

   - **Restricted simplification** keeps the tables small, which speeds up the simulation
     itself, as well as each simplification: 100 generations of 50 diploids at 10 Mb took
     14.5 s with restricted simplification every 10 generations, 16 s every 20, 18 s every 50,
     and 23 s without simplifying until the end; simplifying fully every 10 generations instead
     took 28 s. So every 10 to 20 generations is a reasonable start.
   - **Full simplification** removes the parts of the founders' history that are no longer
     needed. Most founders' lineages are lost well before the `N` or so generations it takes to
     lose almost all of them: a full simplification would remove 22% of the founders' history
     after 10 generations, and 50% after 50 (200 diploids, 1 Mb), and 73 to 89% after 50 (10 or
     30 diploids, 10 Mb), leaving tables a third to a half of the size. But it costs 2 to 10
     times as much as a restricted one, and the time it saves on later restricted
     simplifications only repays it after many of them (an extra full simplification after 50
     of 100 generations, above, cost more than it saved). So simplify fully rarely, e.g. every
     10 to 20 restricted simplifications or less often, mainly to keep the tables from holding
     more than they need. (A rule that adapts to the costs, simplifying fully once the
     restricted simplifications since the last full one have cost as much as it did, would
     need no tuning, but would make the tables depend on timings.)

   Replacing the history with a flat genealogy (each founder inheriting directly from a
   single root, with its own variants as mutations) would be possible, but isn't worth it: with
   restricted simplification, the history costs little each time, while a flat genealogy needs
   iedges wherever a founder's coordinates differ from the root's, at every indel and
   microsatellite where it differs (about 25,000 per founder at 50 Mb, with a microsatellite every
   2 kb), and would make homology between founders unrealistically easy to find.
3. **For testing the algorithms on hard cases,** at small scale, the
   {ref}`single-origin simulator <sec_tools_simulation_single_origin>`, in which every position
   is homologous to every other: the hardest case for finding homology, and for placing
   crossovers allelically.
