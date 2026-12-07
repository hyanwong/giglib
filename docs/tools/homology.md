(sec_tools_homology)=

# Homology

The `giglib.tools.homology` module builds on the homology between two genomes (positions that trace
back to the same position in a common ancestor) found by {meth}`~giglib.Tables.find_homology` (see
{ref}`finding homology <sec_usage_homology>`), as described in the {ref}`homology design note
<sec_design_homology>`. It can join homology into *chains*, which distinguish allelic homology
(long chains, even across many small differences in length, e.g. at microsatellites) from
non-allelic homology (e.g. between copies of a transposable element), pick a random pair of
homologous positions (e.g. for a crossover). Plots of the homology between two genomes, as a
homology plot (akin to a dot plot, but of homology by descent rather than sequence similarity) or
as a matrix of the times to the most recent common ancestor of every pair of positions, are in
{ref}`giglib.tools.viz <sec_tools_viz>` (see the {ref}`homology design note <sec_design_homology>`
for examples).

```{eval-rst}
.. automodule:: giglib.tools.homology
  :members:
```
