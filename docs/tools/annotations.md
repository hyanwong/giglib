(sec_tools_annotations)=

# Annotations

The `giglib.tools.annotations` module lets a simulator record its features (e.g. the loci of
microsatellites, or the element of a family of transposable elements) on *anchors*: nodes at time
+inf, which simplification always keeps. Each feature is an interval of an anchor's genome, and its
pieces in any genome are the positions that descend from that interval. So a simulator's own record
of its features is a cache, which can be worked out again from the GIG alone, e.g. to resume a
simulation. This is the standard approach for every simulator (see {ref}`resuming a simulation
<sec_design_simulators_resuming>` and the {ref}`annotations design note <sec_design_annotations>`):

- {func}`~giglib.tools.annotations.anchored` finds the features recorded under a given key of the
  anchors' metadata;
- {func}`~giglib.tools.annotations.descent` traces them down to the genomes that inherit them,
  with an optional callback for the simulator's own rules about where a feature ends (e.g. at a
  mutated position of a transposable element).

```{eval-rst}
.. automodule:: giglib.tools.annotations
  :members:
```
