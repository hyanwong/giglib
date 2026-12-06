(sec_tools_features)=

# Features from homology

The `giglib.tools.features` module finds *features* of a genome (intervals of it, in the form
drawn by the {ref}`genome maps <sec_tools_viz>` of `giglib.tools.viz`) from its homology with
other genomes, found with {meth}`~giglib.Graph.find_homology`: the region homologous to part of
another genome, with its direction ({func}`~giglib.tools.features.homologous_intervals`), where
its homology with another genome is reversed or missing
({func}`~giglib.tools.features.compared_with`), and the parts of it that descend from each of a
set of founders ({func}`~giglib.tools.features.painted`). They don't need matplotlib. For
examples, see the pages for the simulators with
{ref}`no recombination <sec_tools_simulation_no_recombination>`, with
{ref}`one crossover <sec_tools_simulation_one_break>` (including an inversion), and with
{ref}`small indels <sec_tools_simulation_indels_backward>`.

```{eval-rst}
.. automodule:: giglib.tools.features
  :members:
```
