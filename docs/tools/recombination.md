(sec_tools_recombination)=

# Recombination

The `giglib.tools.recombination` module has rules for placing crossovers between two genomes,
using their homology (found with {mod}`giglib.tools.homology`), shared by the simulators in
{ref}`giglib.tools.simulation <sec_tools_simulation>`. They are *policy*, i.e. choices that depend
on the biology being modelled (see the {ref}`recombination design note <sec_design_recombination>`),
so a simulator can use them, or choose its own. At present, crossovers are allowed in long chains of
homology (a stand-in for allelic homology), where both genomes are in the same orientation, and
outside regions that the simulator excludes. One of the allowed places is
then chosen uniformly, or in proportion to a recombination map inherited from a *map node* (see
{ref}`sec_design_recombination_map_nodes`).

```{eval-rst}
.. automodule:: giglib.tools.recombination
  :members:
```
