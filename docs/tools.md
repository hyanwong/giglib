(sec_tools)=

# Experimental tools

The `giglib.tools` subpackage contains extra functionality that is built on top of
_giglib_, but is **not part of the core API**:

- **Not imported by default.** `import giglib` does not load it, so you need to import it
  explicitly, e.g. `import giglib.tools`.
- **Experimental.** Tools may change, or be removed, without warning, and may only work
  in restricted cases (raising an error otherwise).
- **Built on the public API.** Tools only use the documented _giglib_ API, so they do not
  depend on how _giglib_ stores its data internally (see {ref}`sec_design_storage`).
- **Tested.** Tools are tested along with the rest of _giglib_.
- **Node flags in bits 16-31.** A tool that needs a node flag uses one of bits 16-31, avoiding
  those used by other programs (e.g. bits 17-22, used by _msprime_), and lists it below, so that
  tools don't clash (see the rules for node flags in {ref}`sec_usage_consistency`). Mutation flags
  follow the same rules, and are listed below too.

| Bit | Flag | Module | Status |
|---|---|---|---|
| 16 | {data}`~giglib.tools.simulation.transposable_element_copies.TE_MARK` (mutation flag) | {ref}`giglib.tools.simulation.transposable_elements <sec_tools_simulation_transposable_elements>` | experimental |
| 17-22 | (used by _msprime_, e.g. `msprime.NODE_IS_RE_EVENT`) | | avoided |

The tools are:

- {ref}`sec_tools_indels` (`giglib.tools.indels`): converting between GIGs and tree
  sequences with insertions and deletions, whose coordinates are those of a multiple
  sequence alignment, including microsatellites (e.g. from _msprime_'s microsatellite
  mutation models), whose changes in the number of repeats are indels.
- {ref}`sec_tools_homology` (`giglib.tools.homology`): finding the homology between two
  genomes, and joining it into chains.
- {ref}`sec_tools_features` (`giglib.tools.features`): features of a genome found from its
  homology with others, e.g. an inversion, indels, or which founder each part descends from.
- {ref}`sec_tools_annotations` (`giglib.tools.annotations`): features recorded on nodes at
  time +inf, and found again in the genomes that inherit them, so that a simulator can work out
  its record of its features from the GIG alone.
- {ref}`sec_tools_viz` (`giglib.tools.viz`): plots of genomes (genome maps) and of the
  homology between them.
- {ref}`sec_tools_recombination` (`giglib.tools.recombination`): rules for placing crossovers
  between two genomes using their homology, shared by the simulators.
- {ref}`sec_tools_simulation` (`giglib.tools.simulation`): simple simulators that record
  their genealogies as GIGs, each described on a page of its own.
