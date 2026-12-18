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

(sec_design_annotations)=

# Genome annotations

**Status: Proposed.** How facts can be attached to the positions of genomes in a GIG (e.g. that a
position is in a centromere, is part of a transposable element, or has a particular rate of
recombination or mutation), and kept track of as genomes are rearranged, without a reference
genome and without DNA sequences. Annotations are a general idea, not tied to any one way of making
a GIG: a forward simulator may use them as it runs, a backward simulator may lay them on a
genealogy, and they may be found for genomes in a GIG made in some other way. Simulators are the
main use for now, so many of the examples come from them. Related: {ref}`sec_design_visualisation`,
{ref}`sec_design_recombination_maps`, {ref}`sec_design_recombination`, and {issue}`186`
(suppressing crossovers in centromeres). The practical choices of a simulator that uses
annotations (which features to keep track of as it runs, at what cost, and how to save and resume
without saving them) are in {ref}`sec_design_simulators`.

## Summary

- **The graph already records where each piece of DNA came from.** Many facts about a genome can
  be worked out from that: by following its positions back to ancestors on which the fact was
  written down, or by looking at how its inherited pieces are arranged. Other facts need extra
  information, which the simulator must record.
- **An annotation needn't be stored on every genome.** If it can be worked out from the graph, a
  copy stored on a current genome is just a shortcut (a *cache*), kept for speed. Each simulator
  chooses whether to work an annotation out when it is needed, keep some of it, or pass all of it
  down from parents to children at each birth.
- **Not all annotations are simply inherited.** A value can be inherited unchanged, worked out
  from the genome as it is now, or changed by an event (e.g. a transposable element that lands in
  a centromere). A changed value can only be worked out later if enough is recorded: the change
  itself, or the history that a rule depends on.
- **Simplification is the main difficulty.** Simplifying a GIG removes ancestors that aren't
  needed for the samples' ancestry, and with them, details of what happened at each birth. An
  annotation that is claimed to be reconstructable must give the same answer after simplification
  as before.
- **How a simulator uses annotations is a separate question:** which to keep track of as it runs,
  at what cost in time and memory, and what to save so that it can resume (see
  {ref}`sec_design_simulators`).
- **Recombination rates are the first worked design.** Rates are written on a few flagged
  ancestors (*map nodes*), and a genome's rate at a position is found by tracing back to the
  nearest one, rather than by giving every genome a copy (see
  {ref}`sec_design_recombination_map_nodes`, and {ref}`below <sec_design_annotations_map_nodes>`).
- **_giglib_ provides tools, not a biological model.** It will start with helpers for carrying an
  annotation through the iedges and for tracing it back; caches, recorded changes and
  annotation-aware simplification are added only when a real use needs them.

## Background, for newcomers

A few terms that this note relies on (see {ref}`sec_concepts` for more):

- **Iedge:** a record that one interval of a child's genome is inherited from an interval of a
  parent's genome, with its coordinates in each (so the two can differ, e.g. after an insertion or
  inversion). Following a position back through the iedges is *tracing*.
- **Anchor:** a genome on which a simulator writes facts directly, rather than having them
  inherited (below).
- **Simplification:** removing the parts of a GIG that aren't needed to describe the ancestry of
  the samples (e.g. the current population), to keep a long simulation small. It removes many
  ancestors, and joins the iedges that went through them into iedges that bypass them (see
  {ref}`sec_design_simplification`). Its mutations on a removed ancestor are moved down to the
  nearest kept descendant.
- **Reconstructable:** an annotation of any genome kept in the GIG can be worked out again from
  what the GIG records, at any time, including after simplification.
- **Materialised (or cached):** stored explicitly on a genome, rather than worked out when needed.

## The decisions to make

These are the main choices that this note sets out. Most can be made separately for each kind of
annotation, and by each simulator; _giglib_'s part is to make each option possible and clear.

| Decision | Options | This note's leaning |
|---|---|---|
| Where are facts written? | On anchors (founders, or samples), or where a feature arises (its node of origin) | Both, as suits the feature |
| What determines a value? | Inherited; worked out from the genome as it is now; set by an event; held only by the simulator | Depends on the biology, per kind of annotation |
| How is a value set at an event kept? | Derived again by a rule on the iedges; recorded on the node where it was set; held only by the simulator | Recorded, or derived and then recorded before simplification can hide its evidence |
| What happens on simplification? | Keep the nodes that annotations need (needs a planned option of `simplify`); move recorded changes down to kept descendants, as for mutations | Open |
| Where is it stored? | Node metadata; a new table | Node metadata (a new table would need very strong justification) |
| How is it computed? | Traced back when needed; passed down to each child at birth; an index for sampling | For each simulator to choose (see {ref}`sec_design_simulators`) |

## Why annotations?

In simulations that model the DNA sequence, some properties can be read from the sequence: the
motif of a microsatellite and where it is interrupted, possible coding sequence, and some
preferences of transposable elements (TEs) for where they insert. Others depend on context or
state, such as whether a centromere is active, chromatin, recombination that differs between the
sexes, or whether a TE is silenced. Even a complete sequence does not determine all of these.

A GIG-based simulation can often do without the sequence altogether. The graph records where each
piece of each genome came from, in which orientation, and how the pieces are arranged, which is
enough for many models of how genomes change in structure. An annotation is a way of supplying the
extra information that a particular model needs, or of naming a property that can be calculated
from what the graph already records. It is not necessarily a separate array stored on every
genome.

| Purpose | Examples | Needed while simulating? |
|---|---|---|
| Recombination landscape | Suppression of crossovers near a centromere, hotspots | If the crossover model uses it |
| Where mutations happen | Microsatellite arrays, active TEs, tandem repeats | If used to place mutations on particular features |
| Functional constraints | Exons, essential regions, where insertions are allowed | If used by the mutation model or by selection |
| Looking back | The founder each piece descends from, where repeats came from, inactive TE fragments | Usually not |

A useful principle is to record the facts needed to work out a property, rather than the property
itself. For example, if a region of low recombination is defined by where the centromere is now,
there is no need to give every position in it a rate, and pass that rate down to every child.

## Annotations without a reference

Without a reference genome, a position has no fixed coordinate to attach a fact to: its coordinate
changes with every insertion, deletion and rearrangement in its lineage. What a position does have
is its ancestry. So facts are written on positions of some genomes, called the *anchors*, and other
genomes inherit them through the iedges, as they inherit alleles. The anchors are usually the
founders of a forward simulation, or the samples of a backward one, but a fact can also be written
where it starts, e.g. on the genome in which a microsatellite arose (its *node of origin*, below).
_giglib_ is reference-free throughout, so the anchors are not a reference: they are just the
genomes on which the simulator has written its facts.

(sec_design_annotations_map_nodes)=

### A worked example: recombination rates on map nodes

The design for recombination rates (see {ref}`sec_design_recombination_map_nodes`) is one way of
putting the ideas in this note together, for a sparse, numeric kind of annotation:

- **Anchors** are *map nodes*: nodes with a core flag, `NODE_HAS_RECOMBINATION_RATE`, and a map of
  rates in their metadata. By default this is the default homology root of a simulation's founders, or the
  founders themselves.
- **Recorded changes** are new map nodes: a hotspot that arises in one lineage is a map node where
  it arose, with the new map, which its descendants inherit (model 2, "adopt", in
  {ref}`sec_design_annotations_events` below).
- **Copied features** carry their rates with them: e.g. copies of a TE family that carry a motif
  bound by PRDM9 trace to the family's repeat ancestor, so a map node there with a high rate at
  the motif makes every copy a hotspot, wherever it lands (with caveats about hotspots that erode,
  and about the individual's PRDM9 allele: see {ref}`sec_design_recombination_map_nodes`).
- **Computing** is by tracing: a genome's rate at a position is found by tracing it back to the
  nearest map node, when it is needed (e.g. to accept or reject a proposed crossover), and no genome
  keeps a copy. Extra map nodes made at intervals of (say) a hundred generations could act as a
  *cache*, limiting how far a trace goes, and giving the same rates as tracing further (once
  simplification can keep them).
- **Simplification** keeps the map nodes, and where each kept position traces to in them, so the
  rates are reconstructable. For now, maps are only put on nodes where lineages end (e.g. the
  default homology root, or a repeat ancestor), which simplification always keeps; a map on any other node
  needs simplification to keep flagged nodes ({issue}`244`).
- **Breaks:** the rate of a break is taken to be the rate of the base before it, so that it is a
  property of positions, and a break at a new adjacency needs no rule (see
  {ref}`sec_design_annotations_breaks`).

Unlike the general recorded changes below, which can cover just part of a genome, a map node's map
covers the whole of its genome, so a trace can stop at the first map node it reaches. This suits a
sparse kind of annotation, whose whole map is cheap to copy into a new map node, but not a dense
one (e.g. 25,000 microsatellites), for which a change to one interval would need a copy of them all.

## Three separate choices

For each kind of annotation, three choices can be made separately:

| Choice | Question | Possibilities |
|---|---|---|
| What it means | What determines the value? | Inheritance, the genome as it is now, sequence, history, a random choice or other model state |
| What is recorded | What information is kept? | Annotations on the anchors, recorded changes, mutations, the simulator's current state |
| How it is computed | How is the value found when it is needed? | Tracing back on demand, a partial cache, a full copy on each genome, an index for sampling |

Whether an annotation is stored on each genome (*materialised*) is about the third choice. Whether
it can be reconstructed is about the second. The first decides what must be recorded. A random
annotation can be fully reconstructable if the values that were actually chosen are recorded,
and a deterministic one can fail to be reconstructable if simplification discards the history
that its rule depends on.

For a reconstructable annotation, every exact way of computing it must give the same answer. They
can differ in cost, and ways of sampling (e.g. choosing which feature mutates) needn't use random
numbers in the same order, but they must implement the same biological model and the same
probabilities.

## Four kinds of information about genomes

These are different ways in which a property of a genome can be determined. One model can use
several of them at once.

The schematics in this note are small GIGs, built by hand and drawn with
{func}`~giglib.tools.viz.plot_inheritance` (see {ref}`sec_tools_viz_inheritance`), whose code can
be shown, and copied for other figures.
They illustrate what annotations mean, not results of simulations. This helper is used by the
figures:

```{code-cell}
:tags: [hide-input]

import matplotlib.pyplot as plt

import giglib as gigl
from giglib.tools import viz
from giglib.tools.features import homologous_intervals


def inherit(tables, child, parent, *pieces):
    # Each piece is (child_left, child_right, parent_left, parent_right).
    return [
        tables.iedges.add_row(child, parent, child_left=cl, child_right=cr, parent_left=pl, parent_right=pr)
        for cl, cr, pl, pr in pieces
    ]


TE_COLOUR = "tab:orange"
REGION_COLOUR = "tab:purple"
VALUE_COLOUR = "goldenrod"
NEW_COLOUR = "tab:green"
```

### A. Annotations inherited directly

An annotation is written on an interval of an anchor, or of the genome in which a feature
originates, and other genomes inherit it through the iedges. If position $x$ of child $u$ is
inherited from position $y$ of parent $v$, then for an annotation $a$,

$$
a_u(x) = a_v(y).
$$

So a copied interval keeps its annotation, a deletion removes the deleted part of it, and a
duplication makes more material with the same annotation:

```{code-cell}
:tags: [hide-input]

tables = gigl.Tables()
A, B = (tables.nodes.add_row(t) for t in (1, 0))
# A's interval 30-50 is duplicated in B.
inherit(tables, B, A, (0, 50, 0, 50), (50, 70, 30, 50), (70, 120, 50, 100))
gig = tables.graph()
rows = [[A], [B]]
features = {u: {"annotated material": homologous_intervals(gig, u, A, 30, 50)} for u in (A, B)}
_, ax = plt.subplots(figsize=(8, 2.5))
viz.plot_inheritance(
    gig, rows, features=features, labels={A: "Anchor", B: "Child"},
    bands="features", colours={"annotated material": VALUE_COLOUR},
    outline={"annotated material"}, align="left", label_ends=False, legend=False, ax=ax,
)
ax.set_title("Both copies inherit the annotation");
```

**An annotation covers regions, not points.** It gives a value to every position, and is stored as
the intervals over which the value is the same (adjacent intervals with the same value merged). It
isn't a set of points (e.g. where a centromere starts), as only regions are inherited correctly
through rearrangements: a microsatellite's annotated region grows when it expands by copying a
unit, with no special logic; if the start of a centromere is deleted, the rest of it is still
annotated as centromeric (had only its start been recorded, the deletion would have lost it); and
each copy of a tandem duplication carries the region's value.

**Each kind of annotation has a type of value:** discrete (e.g. whether a position is in a
centromere), categorical (e.g. which gene, or which founder, a position descends from), or numeric
(e.g. a rate). It also has a default for *new material* (inserted positions with no parent: see
{ref}`sec_design_insertions`), which may need to be distinguished from "unknown". **A kind can be
oriented:** each interval then also has a direction, which is reversed when it is inherited through
an inversion, so e.g. the relative orientation of two TE copies can be read from it. Several kinds
can be used at once, each carried separately.

This kind of annotation suits founder identity, descent from an ancestral exon, TE family, and
descent from an ancestral repeat unit. It describes where material came from, not necessarily
what it does now.

An inherited annotation can be found by tracing a position or interval back to its annotated
ancestor, or passed down to each child as it is born. Both give the same answer. Simplification
keeps it if it keeps the ancestors that carry the annotation, or an equivalent record of the
annotation. The node on which an annotation is written is not necessarily a root or a founder, so
keeping only the roots is not enough in general.

### B. Properties of how a genome is arranged now

Not every useful property needs to be inherited as a value. Many can be calculated from the
material a genome has inherited and how it is arranged: e.g. the length of a repeat array, how many
copies of a feature there are and their orientations, or whether a TE copy is still intact, i.e.
has the arrangement that a model requires of an active element:

```{code-cell}
:tags: [hide-input]

# A 300 bp TE copy interrupted by 50 bp of other material.
tables = gigl.Tables()
T, F, G = tables.nodes.add_row(1), tables.nodes.add_row(1), tables.nodes.add_row(0)
inherit(tables, G, T, (50, 150, 0, 100), (200, 400, 100, 300))
inherit(tables, G, F, (0, 50, 0, 50), (150, 200, 50, 100), (400, 450, 100, 150))
tables.sort()
gig = tables.graph()
features = {
    T: {"TE": homologous_intervals(gig, T, T, 0, 300)},
    G: {"TE": homologous_intervals(gig, G, T, 0, 300), "insertion": ([150], [200])},
}
rows = [[T], [G]]
_, ax = plt.subplots(figsize=(8, 2.6))
viz.plot_inheritance(
    gig, rows, features=features, labels={T: "Ancestral TE", G: "Descendant"},
    label_ends=False, colours={"TE": TE_COLOUR, "insertion": NEW_COLOUR}, legend=False, ax=ax,
)
x, y = viz.inheritance_layout(gig, rows)[T]
ax.text(x + 150, y + 0.15, "300 bp", ha="center", va="center", color="white", fontweight="bold")
x, y = viz.inheritance_layout(gig, rows)[G]
ax.annotate(
    "insertion", (x + 175, y + 0.3), xytext=(x + 175, y + 0.6),
    ha="center", va="bottom", arrowprops={"arrowstyle": "-", "color": NEW_COLOUR},
);
```

The TE material is all still there, but whether the copy is intact can be worked out by comparing
the order and orientation of its pieces in the descendant with those of the ancestral TE. In a
simple model, the insertion makes the copy inactive; in a more detailed one, an insertion in a part
that isn't needed might not, or mutations of its sequence might matter too. The GIG doesn't say
which: the rule is part of the model.

Properties like these can be reconstructed without recording anything at each birth, though they
may need more than a look-up at one position (e.g. tracing neighbouring intervals, or finding the
ends of an array). The annotations they start from, and the mappings through the iedges, must
survive simplification.

(sec_design_annotations_events)=

### C. Values changed by events, or that depend on history

Suppose a TE moves into a region of low recombination. Tracing the TE back through the iedges leads
to where it came from, not to where it landed. There are at least three different models of its
recombination rate:

1. **Inherit:** the TE keeps the value of where it came from.
2. **Adopt when it lands:** the TE takes the value of where it lands, when it is inserted, and its
   descendants inherit that value from then on (unless some other rule changes it).
3. **Evaluate in the current context:** the TE has a low rate while it is in a region of low
   recombination, whatever its source, and whatever happened earlier.

With map nodes ({ref}`above <sec_design_annotations_map_nodes>`), model 1 is what tracing gives,
model 2 needs a new map node where the TE landed, and model 3 needs a rule applied when the rate is
used, as tracing alone can't give it. The values of the source and destination could also be
combined (e.g. the larger, the smaller or the mean, for a numeric value). This is a property of each kind of annotation, not of the event: a
TE that lands in a centromere can keep its family (inherit), and also become centromeric (adopt).
For adopting or combining, the simulator must also say what counts as an insertion, and what
happens when the insertion is exactly at a boundary between two values (e.g. take the value on its
left). A TE insertion, a translocation and the extra copy of a tandem duplication can give the same
iedges, so a rule that depends on the kind of event can't always be recovered from the iedges alone.

```{code-cell}
:tags: [hide-input]

# A TE moved into a centromeric region, then out again.
tables = gigl.Tables()
A, B, C = (tables.nodes.add_row(t) for t in (2, 1, 0))
te_in_B = inherit(tables, B, A, (0, 10, 0, 10), (10, 35, 20, 45), (35, 45, 10, 20), (45, 100, 45, 100))[2]
te_in_C = inherit(tables, C, B, (0, 35, 0, 35), (35, 70, 45, 80), (70, 80, 35, 45), (80, 100, 80, 100))[2]
gig = tables.graph()
features = {
    u: {"centromere": homologous_intervals(gig, u, A, 35, 65), "TE": homologous_intervals(gig, u, A, 10, 20)}
    for u in (A, B, C)
}
rows = [[A], [B], [C]]
_, ax = plt.subplots(figsize=(8, 3))
viz.plot_inheritance(
    gig, rows, features=features, labels={A: "Original location", B: "Moved in", C: "Moved out"},
    bands="none", lines=[te_in_B, te_in_C], label_ends=False,
    colours={"centromere": REGION_COLOUR, "TE": TE_COLOUR}, outline={"TE"}, legend=False, ax=ax,
)
layout = viz.inheritance_layout(gig, rows)
for u, rate in [(A, "normal rate"), (B, "low rate"), (C, "normal rate")]:
    x, y = layout[u]
    ax.annotate(rate, (x + 100, y), xytext=(0, -2), textcoords="offset points", ha="right", va="top", fontsize=8)
ax.set_title("A rate evaluated in the current context");
```

Here the coloured regions show which material descends from the centromere and from the TE, and
the rates are those of a model in which recombination depends on the region a position is in now
(model 3), not on a rate carried by the TE. The three models are biologically different, even if
some histories give the same answer: e.g. adopting a low rate when the TE lands, and inheriting it
from then on (model 2), gives a different answer from model 3 once the TE moves out again.

Values set when an event happens (an adopted value, or an ID given to a new TE copy) can be made
reconstructable in two ways:

- **Derived:** worked out again later, by a rule that depends only on what is recorded, e.g. "material
  from elsewhere, between iedges from positions that are adjacent in the parent, adopts the value at
  that junction in the parent", or a copy ID made from the node and position of the insertion.
  Nothing extra is stored, but the rule can't depend on random choices, or on the kind of event, and
  it can be defeated by simplification (below).
- **Recorded:** the value that was actually chosen is written on the interval it applies to, and
  inherited from then on. Then the rule that chose it can be anything, including random choices, or
  information from outside the graph (e.g. a hotspot that arises in one lineage). This is like
  recording a mutation, except that it applies to an interval rather than to one position.

### D. Current simulator state, with no reconstructable history

A simulator may also choose not to record the history of some information, e.g. which TEs are
active, epigenetic states, cached fitnesses, or temporary modifiers. It must keep enough of this
state to implement its model, but needn't keep it for genomes that can no longer be parents.

This state is then the only record, not a cache of something in the GIG, although its indexes and
other redundant copies may still be optional. Values held only by the simulator are allowed, and
are no slower, but can't be checked by tracing, and are lost for past genomes. To resume a
simulation from its output, the current genomes' values must be written into the output (see
{ref}`sec_design_simulators_resuming`).

(sec_design_annotations_reconstructing)=

## Simplification and reconstructability

The main condition is not that annotations must be inherited, but that enough information must
survive simplification to work out every annotation that is claimed to be reconstructable.

Let $A(G,u,c,x)$ be the value of an annotation at position $x$ of chromosome $c$ of node $u$ of a
GIG $G$, worked out from its recorded sources and rules. Let $S$ be simplification, together with
whatever is done to keep the annotations' sources and recorded changes. For each position kept in
a genome of interest, we require

$$
A(G,u,c,x) = A(S(G),u',c,x),
$$

where $u'$ is $u$'s new node ID (simplification renumbers the nodes it keeps, but doesn't change
their coordinates). If an output deliberately cuts off the ancestry, or drops annotations, this
guarantee may not hold, and that should be stated.

**A rule on the iedges is not automatically unchanged by simplification.** When simplification
removes a node, the iedges through it are joined into iedges that bypass it, which can erase the
arrangement that existed when the rule was applied. Here a TE is moved into a region, and a later
deletion removes the region around it:

```{code-cell}
:tags: [hide-input]

# The TE is moved into a region; subsequent deletions remove all its regional flanks.
tables = gigl.Tables()
A, B, C = (tables.nodes.add_row(t) for t in (2, 1, 0))
te_in_B = inherit(tables, B, A, (0, 10, 0, 10), (10, 45, 20, 55), (45, 55, 10, 20), (55, 100, 55, 100))[2]
inherit(tables, C, B, (0, 30, 0, 30), (30, 40, 45, 55), (40, 60, 80, 100))
gig = tables.graph()
features = {
    u: {"region": homologous_intervals(gig, u, A, 40, 80), "TE": homologous_intervals(gig, u, A, 10, 20)}
    for u in (A, B, C)
}
rows = [[A], [B], [C]]
_, ax = plt.subplots(figsize=(8, 3))
viz.plot_inheritance(
    gig, rows, features=features, labels={A: "Ancestor", B: "Insertion", C: "Descendant"},
    bands="features", lines=[te_in_B], align="left", label_ends=False,
    colours={"region": REGION_COLOUR, "TE": TE_COLOUR}, legend=False, ax=ax,
)
x, y = viz.inheritance_layout(gig, rows, align="left")[C]
ax.annotate("flanks deleted", (x + 60, y + 0.15), xytext=(8, 0), textcoords="offset points", va="center")
ax.set_title("Does the TE keep the value it adopted?");
```

```{code-cell}
:tags: [remove-cell]

# (not shown) The descendant has the TE, at 30-40, but none of the region around it
assert features[C]["TE"][0].tolist() == [30] and features[C]["TE"][1].tolist() == [40]
assert len(features[C]["region"][0]) == 0
```

If the node where the TE landed is simplified away, the descendant's iedges lead straight back to
the ancestor, and nothing shows that the TE was ever in the region:

```{code-cell}
:tags: [hide-input]

# The iedges from C directly to A, as they are once B is bypassed (built by hand, not by simplify).
tables = gigl.Tables()
A, C = (tables.nodes.add_row(t) for t in (2, 0))
inherit(tables, C, A, (0, 10, 0, 10), (10, 30, 20, 40), (30, 40, 10, 20), (40, 60, 80, 100))
gig = tables.graph()
features = {
    u: {"region": homologous_intervals(gig, u, A, 40, 80), "TE": homologous_intervals(gig, u, A, 10, 20)}
    for u in (A, C)
}
_, ax = plt.subplots(figsize=(8, 2.3))
viz.plot_inheritance(
    gig, [[A], [C]], features=features, labels={A: "Ancestor", C: "Descendant"},
    bands="features", align="left", label_ends=False,
    colours={"region": REGION_COLOUR, "TE": TE_COLOUR}, legend=False, ax=ax,
)
ax.set_title("Bypassing the insertion: where the TE landed is lost");
```

```{code-cell}
:tags: [remove-cell]

# (not shown) The same as before B was bypassed, so the iedges can't tell whether the TE was
# ever in the region
assert features[C]["TE"][0].tolist() == [30] and features[C]["TE"][1].tolist() == [40]
assert len(features[C]["region"][0]) == 0
```

If the value is evaluated in the current context (model 3), the lost history doesn't matter. If
the TE adopted a value when it landed (model 2), it does. Different histories can give the same
iedges after simplification but different annotations, and no algorithm can tell them apart from
the simplified graph alone. Even without a deletion, other events before the next node that is kept
(another insertion at the same place, or a crossover at the TE's edge) can hide where it landed. So
a derived value can't simply be worked out again after simplification. Either simplification keeps
the node where its rule was applied, or the value is turned into a recorded one, which can then be
moved down like a mutation (below): by the simulator, when the event happens, or by simplification,
which would need to know the rule, and apply it at the node before bypassing it.

So we distinguish keeping the ancestry of positions, keeping the values of annotations, and keeping
the exact events that produced those values. We often want the first two without the third.

### Recording changes

A record of a change can be thought of as

```
(node, chromosome, left, right, annotation_kind, value)
```

meaning that this half-open interval of this node takes this value. A more recent change along a
lineage overrides an older one. How orientation, missing values, and overlapping changes on the
same node are handled must be defined by each kind of annotation. Such a record is an *annotation
mutation*, rather than a mutation of the sequence. An annotation written on an anchor can be seen
as the first such change.

```{code-cell}
:tags: [hide-input]

tables = gigl.Tables()
A, B, C = (tables.nodes.add_row(t) for t in (2, 1, 0))
inherit(tables, B, A, (0, 100, 0, 100))
inherit(tables, C, B, (0, 20, 0, 20), (20, 90, 30, 100))
gig = tables.graph()
features = {u: {"new value": homologous_intervals(gig, u, B, 40, 60)} for u in (B, C)}
rows = [[A], [B], [C]]
_, ax = plt.subplots(figsize=(8, 3))
viz.plot_inheritance(
    gig, rows, features=features, labels={A: "Ancestor", B: "Change", C: "Descendant"},
    bands="features", align="left", label_ends=False,
    colours={"new value": VALUE_COLOUR}, legend=False, ax=ax,
)
x, y = viz.inheritance_layout(gig, rows, align="left")[B]
ax.annotate(
    "new value", (x + 50, y + 0.3), xytext=(x + 50, y + 0.75), ha="center", va="center",
    arrowprops={"arrowstyle": "->", "color": VALUE_COLOUR, "linewidth": 2},
)
ax.set_title("The new value is inherited from then on");
```

**To begin with, these can be stored in node metadata,** on the node where the change was made,
as can the anchors' annotations. Node metadata moves with its node when nodes are renumbered (e.g.
by {meth}`~giglib.Tables.sort` or {meth}`~giglib.Tables.simplify`), so needs no extra bookkeeping,
although node IDs stored *inside* metadata, or in the simulator's own indexes, still need remapping
(e.g. with the node map that `simplify` returns), or stable identifiers. Simplification must also
keep these nodes, and the ancestry through them that is needed to work out the value, not just
their IDs. **This needs a planned extension of {meth}`~giglib.Tables.simplify`:** keeping a given
set of nodes, e.g. those with a flag ({issue}`244`, and see {issue}`353` for its arguments). Its
`keep` argument now only chooses between keeping branch points and keeping every ancestral node,
and marking the nodes as samples would keep them, but also all of their ancestry. A rule that depends
on the flanks of an insertion may need more history than the node where it was applied, so
recording its outcome is safer.

Recombination maps may be the first use of this: a *map node* is flagged, has a complete map in its
metadata, and gives the rates of its descendants' positions, found by tracing up to it (see
{ref}`sec_design_annotations_map_nodes`, and {ref}`sec_design_recombination_map_nodes`). Maps are
put only on nodes where lineages end, which simplification keeps already; with the option to keep
flagged nodes, they could go anywhere.

**Keeping every node where an annotation changes may become expensive.** For example, a genome
with 25,000 microsatellites, each mutating at a rate of $10^{-4}$ per generation, has 2.5 mutations
per generation on average; if they are independent, about 92% of births have at least one. Ordinary
expansions and contractions needn't record a change, though, if a microsatellite's label is
inherited and its length is worked out from its arrangement (kind B). Changes that are rare
compared with births, such as TE insertions, cost little. But keeping nodes for frequent changes
that aren't inherited could badly limit simplification.

If that becomes a problem, simplification could move recorded changes down onto the intervals of
the descendants that it keeps, as it moves the mutations of a node it bypasses down to the node
below that is kept. A change to an interval may
then need splitting, reversing, duplicating or clipping, and parts that are overwritten or have no
descendants can be dropped (subject to the condition above). The original time and identity of the
event would need to be kept separately, if they matter. A table of interval changes (like the
mutation table, but for intervals) could hold the same records as node metadata, but adding a table
to the core of _giglib_ would need very strong justification.

**A change at a single point can be recorded as a mark:** a mutation row flagged to change no base
(see {ref}`sec_design_mutations_marks`). Simplification already moves marks down, and removes those
that no sample inherits, as for other mutations, so they need neither kept nodes nor metadata. This
only works for a value that can be read at one point, though: changes to intervals still need the
records above. The planned simulator of transposable elements will record the death of a copy this
way ({issue}`423`, and see below).

## Storing and computing annotations

A reconstructable annotation has a primary record (the GIG, the annotations' sources, any recorded
changes, and the rules for working values out). Several ways of computing from it can coexist:

| Representation | Typical use |
|---|---|
| Tracing back on demand, for a position or an interval | An occasional check, or looking back after a simulation |
| A partial cache | Regions that are often queried, or the features that are currently active |
| A full copy on each current genome | Fast repeated look-ups, and copying to children |
| An index for sampling | Choosing features or breaks in proportion to a rate |

Which to use is a choice for each kind of annotation, and each simulator, by cost: see
{ref}`sec_design_simulators`.

A genome's annotation can also be found when needed, by tracing a lineage back until it reaches
an anchor, a recorded value or new material. Tracing a position can often also give the span of
positions around it that have the same ancestry; the annotation is the same over the part of that
span that maps into a single interval of the ancestor's annotation (or of a recorded change), as an
anchor can have different values within one inherited interval.

## Biological examples

### Microsatellites

A microsatellite's repeat units are copies of one another, so it can be annotated where the copying
started: on an interval of its *node of origin* (its first unit). Its repeat material is then the
positions whose lineages pass through that interval, not all the positions ultimately homologous to
it (in a single-origin simulation, everything is homologous to everything else at some level, so
homology alone says little).

- **A microsatellite with no recorded history,** e.g. one converted from msprime with
  {func}`giglib.tools.indels.from_tree_sequence`, already has a *repeat ancestor*: a node at time
  +inf whose genome is a single repeat unit, of which all its units are copies, with metadata saying
  which microsatellite it is.
- **A microsatellite that arises during a simulation** has as its node of origin the genome in
  which it arose, which a simulator could record in the same way. The forward microsatellite
  simulator doesn't model these yet. Either way, the node of origin needn't be a founder of the
  forward simulation.

From its node of origin and the length of its unit, a model can work out where an array starts and
ends and how many units it has, with rules for interruptions, orientation and boundaries. Copying a
unit expands the array, and deleting one contracts it, with no change of label. An array duplicated
elsewhere becomes two separate runs with the same label (which `Loci` can't represent), and so does
one interrupted by an insertion, as real interrupted repeats are. But adjacent copies can't be told
apart from one longer array, so copy number is the number of separate runs, not of duplications;
for a tandem repeat, this is arguably right. The model must also say what counts as one locus, e.g.
for the mutation model. If the last unit is deleted, a model that allows the array to re-expand from
nothing may need to keep a boundary, or some other identity of the locus, separately from its repeat
material.

Alternatively, repeats could be found from the ancestry alone, as adjacent intervals that map back
periodically to the same ancestral positions. This won't find repeats that are only similar in
sequence, and may find repeats by ancestry that have since diverged in sequence. How far back to
look, the period, and how to treat higher-order repeats would all need defining.

Microsatellites change length mainly by replication slippage, which needs a mutation process of its
own, and so an annotation that says which material is a microsatellite locus, and its unit length.
Crossovers can be allowed in them too. How a simulator can keep track of them, or avoid doing so,
is in {ref}`sec_design_simulators`.

### Centromeres and recombination

Centromeric repeat material, the identity of a functional centromere, and the recombination
landscape around it are different things. The first may be inherited; the other two depend on
context. Duplicating a centromeric repeat elsewhere doesn't necessarily create a functional
centromere, and a TE inserted into a centromeric region may have suppressed recombination without
being centromeric satellite DNA:

```{code-cell}
:tags: [hide-input]

tables = gigl.Tables()
P, C = tables.nodes.add_row(1), tables.nodes.add_row(0)
te = inherit(tables, C, P, (0, 10, 0, 10), (10, 45, 20, 55), (45, 55, 10, 20), (55, 100, 55, 100))[2]
gig = tables.graph()
features = {
    u: {"region": homologous_intervals(gig, u, P, 40, 80), "TE": homologous_intervals(gig, u, P, 10, 20)}
    for u in (P, C)
}
rows = [[P], [C]]
_, ax = plt.subplots(figsize=(8, 2.5))
viz.plot_inheritance(
    gig, rows, features=features, labels={P: "Parent", C: "Child"}, bands="none", lines=[te],
    label_ends=False, colours={"region": REGION_COLOUR, "TE": TE_COLOUR}, legend=False, ax=ax,
)
x, y = viz.inheritance_layout(gig, rows)[C]
starts, ends = features[C]["region"]
left, right = min(starts), max(ends)
bracket = [(x + left, y - 0.05), (x + left, y - 0.12), (x + right, y - 0.12), (x + right, y - 0.05)]
ax.plot(*zip(*bracket), color=REGION_COLOUR, linewidth=2)
ax.text(x + (left + right) / 2, y - 0.17, "low recombination throughout, including the TE", ha="center", va="top")
ax.set_ylim(-0.3, 2);
```

A first simulator can keep one small functional interval per chromosome, and update its ends
through rearrangements and as the centromere expands and contracts. The rate of crossovers is then
worked out from that interval, rather than inherited by every position (model 3 of kind C, above).
This is an assumption of the model: more general rearrangements, loss of a centromere, duplicated
centromeres and neocentromeres need explicit rules. Centromere expansion can use an annotation of
the repeat unit's origin separately. The forward microsatellite simulator does something simpler:
its centromere's repeat ancestor is a map node with its own rate, so every copy of its unit
inherits that rate (model 1), wherever it goes.

### Transposable elements

There are three levels to distinguish: a TE's **family**, its individual **copies**, and whether a
copy is **active**. A family label and orientation follow the inherited material. A particular copy
may be split by insertions into it, or cut short by deletions, and whether it is active may depend
on its arrangement, its sequence, or a random state. So a TE copy is not simply a run of positions
with the same family label.

- **A new copy can be given its own ID**, if the model needs to group the pieces of one insertion.
  Its family is inherited from its source, but its ID is assigned when it is inserted, so is a value
  set at an event (kind C): recorded, or derived from the node and position of the insertion. From
  then on, its descendants inherit the ID. A TE copied as part of a larger duplication (e.g. a
  segmental duplication) keeps its ID, so one ID can have several copies in a genome; the ID marks
  an insertion, not a copy in the current genome. Adjacent copies must not be merged by accident if
  they can transpose independently.
- **A TE inserted into another** leaves the outer TE's material on either side of it, with the same
  ID, so the two pieces can be recognised as one disrupted element. Whether it is still intact can
  be worked out by tracing its arrangement (kind B), or the simulator can record a change of its
  activity, e.g. as a mark at a fixed *activity site* of the copy, placed when it dies
  ({issue}`423`). A copy's activity site comes from a single lineage, so two dead copies can't join
  into an active one. An excision, a partial deletion, or recombination between a retrotransposon's long
  terminal repeats can leave fragments, which keep the ID.
- **For non-allelic homologous recombination (NAHR)** between copies (see
  {ref}`sec_design_recombination`), their family and orientation can identify candidates, but don't
  say which positions correspond. Where copies in the founders have no recorded common ancestor, the
  family label alone doesn't give the homology of positions that crossovers need. A shared repeat
  ancestor (as for microsatellites converted from msprime), or a separate model based on sequence,
  could provide it.
### Exons and other functional regions

Descent from an ancestral exon is an inherited property, but whether a copy is still a functional
exon may depend on reading frame, sequence, orientation, neighbouring features and expression. A
simple model can forbid or penalise TE insertions in material annotated as exonic, without
reconstructing any sequence. A more detailed model may need explicit mutations or more state. The
model, not the helper that carries annotations, defines these rules.

### Annotations as the basis of rules, and of drawing

Annotations give one mechanism for rules that are special cases in the simulators now: crossovers
excluded where the microsatellite or centromere annotation is set, TEs inserted only outside genes,
and so on. And an annotation of a genome is a set of intervals for each value, which is the form of
the *features* drawn by {func}`giglib.tools.viz.plot_genome`, so drawing annotations needs nothing
new.

(sec_design_annotations_breaks)=

## Positions and breaks

Some properties apply to *positions* (e.g. whether a position is in a centromere, or its mutation
rate); others apply to the *breaks* between adjacent positions: a crossover happens between two
positions, so a recombination rate is a property of the break $b$, between positions $b-1$ and $b$.

The difference matters where one iedge ends and the next begins. A break inside an iedge is
inherited: its two positions are adjacent in the parent too (in the opposite order, through an
inversion). At the join between two iedges, the two positions may still be adjacent in the parent
(e.g. where an iedge was split for some other reason), in which case the break is inherited from
there, but if they aren't, the rearrangement has made a new adjacency, which no ancestor has, so the
break has no value to inherit, and needs a default or a rule from the model. Simplification can
remove the evidence of where new adjacencies were made, so labels for breaks made at events need
the same care as other values set at events. What happens at the ends of chromosomes must also be
defined.

A rate of events at breaks can avoid all of this by belonging to the *base before* the break, so
that it is a property of a position after all. This is proposed for recombination rates (see
{ref}`sec_design_recombination_map_nodes`): every break then has an inherited rate, including new
adjacencies, at the cost of a shift of one base through each inversion, and of junctions taking the
rate on their left.

**Going up needs a rule for disagreements.** Going down, a position inherits from exactly one
position of one parent, so its value is well defined. Going up (in a backward simulation), a
position of an ancestor can be inherited by several descendants, whose values may differ. A backward
simulator needs a rule: e.g. require them to agree, and raise an error if they don't (which
probably means the anchors' annotations were set up wrongly), or a way of resolving conflicts.

## Lessons from SLiM

[SLiM](https://github.com/MesserLab/SLiM), the forward simulator that records tree sequences, has
features too (its *genomic elements*, and maps of recombination and mutation rates). In SLiM, every
genome shares one coordinate system, so its features are fixed intervals of a chromosome, defined
once, and never move: it doesn't face the main problem of this note. But several of its solutions
carry over to annotations (and others to simulators, see {ref}`sec_design_simulators`):

- **Rate maps are stored as change points:** the end of each run of constant rate (separately for
  each sex), as proposed here for annotations.
- **Two ways of keeping nodes through simplification.** SLiM can *remember* an individual, which
  makes it a sample, keeping all its ancestry for ever, or *retain* it, which keeps its nodes only
  where they are still ancestral to the samples, so that they disappear once nothing inherits from
  them. Nodes where annotation changes are recorded need the second: kept wherever they matter, and
  no longer. This is a precise specification for the planned option of `simplify` to keep flagged
  nodes ({issue}`244`).
- **Policies for overlapping values.** When a mutation arises where there already is one, each
  type of mutation says whether to *stack* them (keep both), *keep the first*, *keep the last*, or
  *accumulate* (add their effects). These are much like the insertion policies here: inherit (keep
  the first), adopt (keep the last), and combine (accumulate). SLiM's names may be worth borrowing.
- **Properties of the current sequence are worked out, not inherited.** In SLiM's nucleotide
  models, the ancestral sequence is stored once, with mutations on top, and the rate of mutation can
  depend on the neighbouring bases: kind B above.

## Helpers and steps

The helpers would be in `giglib.tools`, for simulators to use or not, with the numerical work kept
separate from drawing, as in {ref}`sec_design_visualisation`:

1. **An annotation along a genome:** values over intervals (of positions, or of breaks), with the
   value and span at a point, and, for rates, the total, the running total, and its inverse (to
   choose a break or feature in proportion to its rate).
2. **Carrying an annotation through an iedge,** from parent to child (or child to parent), through
   its {class}`~giglib.PositionMap`, reversed through an inversion, with a default for what isn't
   inherited (new material, and breaks at new adjacencies).
3. **Finding a genome's annotation by tracing,** back to the anchors and recorded changes. This is
   for genomes that aren't current, and for tests: annotations passed down during a simulation must
   equal those found by tracing.

These are proposed steps, each a separate pull request, not requirements of every simulator (the
steps for simulators themselves, e.g. replacing `Loci`, are in {ref}`sec_design_simulators`):

1. **Inherited annotations of intervals, carried down:** helpers 1 and 2, with defaults for new
   material, orientation and merging, and tests through duplications, deletions, inversions and new
   material. Benchmark carrying a 25,000-interval annotation through a typical child's iedges
   (aiming for well under 0.1 ms per birth).
2. **Tracing:** helper 3, tested against annotations passed down in the single-origin simulation,
   before and after simplification. {func}`~giglib.tools.features.painted` and
   {func}`~giglib.tools.features.homologous_intervals` are then annotations found by tracing, so
   could be written with it, giving the same results.
3. **Derived properties:** examples of working out an array's extent from its node of origin and
   unit length, and whether a feature is intact, without full copies on every genome.
4. **First biological uses:** a small functional centromere interval, origins of TEs, and
   insertion policies (inherit, adopt, combine, and the rule at boundaries).
5. **Recombination maps on map nodes:** the design in {ref}`sec_design_recombination_map_nodes`,
   with rates found by tracing to the nearest map node, and crossovers placed by thinning. Done in
   the tools, and used for the forward microsatellite simulator's centromere, whose repeat ancestor
   is a map node ({issue}`399`); a centromere that stays cold in the single-origin simulation as it
   expands would be the next use.
6. **Recorded changes:** where a model needs values that the ancestry doesn't give, record them in
   node metadata, with their nodes kept by simplification (once it can keep flagged nodes,
   {issue}`244`), and test resuming and
   simplification. Keep state that needn't be reconstructed outside these helpers.
7. **Moving recorded changes during simplification, and going up:** only if keeping their nodes
   proves too expensive; and carrying annotations up, with a rule for disagreements, when a backward
   simulator needs it.

### Tests and benchmarks

- Small examples of duplications, deletions, inversions, translocations, new material, a TE inserted
  into another, and overlapping changes; breaks inside iedges and at joins, both real new adjacencies
  and joins that aren't; clipping and orientation; adjacent TE copies with different IDs; interrupted
  arrays; and IDs that survive renumbering.
- Tracing compared with annotations passed down or cached, before and after simplification
  (including restricted simplification). Cases where a naive rule fails after simplification, and
  that the chosen policy (recording, moving changes down, or keeping nodes) fixes.

## Decided

- **Several annotations at once** (e.g. a centromere label and a recombination rate) are separate
  kinds, each carried separately, as each has its own type of value and insertion policy.
- **Loci whose lengths change** (e.g. microsatellites) are annotations of regions: the region grows
  and shrinks with the array.
- **No new table in the core** for now: anchors' annotations and recorded changes go in node
  metadata, and a table would need very strong justification.

## Open questions

- **What should the helpers expose:** the value and span at a point, queries over intervals,
  iterating over features, sampling in proportion to rates, or separate interfaces for these?
- **Which properties can be worked out cheaply** from the ancestry and arrangement, and which need
  state or recorded changes? Which are worth reconstructing at all? Are rules on the iedges flexible
  enough for the biology needed (e.g. TE insertion preferences, centromere drive), or will most
  values set at events need recording?
- **Keep nodes, or move changes down?** Simplification can keep the nodes where values were
  recorded or rules applied (with the planned option to keep flagged nodes, {issue}`244`), or move
  recorded changes down onto the descendants it keeps, as it moves mutations. Should derived values
  be recorded by the simulator when the event happens, or by simplification, which would then need
  the rules? What happens when the history is cut off (e.g. at a horizon)?
- **How does a functional region respond** to insertions at its boundary, inversions, translocations,
  or the loss of its original material? Which rules are about the current context, rather than
  inherited labels? Which rule applies to an insertion exactly at a boundary, and which ways of
  combining numeric values are needed?
- **How are a TE's family, insertion ID, current copies, intactness and activity told apart,**
  especially after segmental duplications and insertions into other TEs? Can an index of only the
  active copies support reactivation and NAHR? How should TE families be set up in founders converted
  from msprime, so that each family's copies are homologous through a repeat ancestor, as
  microsatellites are?

## Design principle

The analogy with sequences is useful: ancestral states and mutations are a compact primary record,
and a genome's sequence is one way of materialising it. Annotations can have ancestral values and
recorded changes in much the same way, with properties worked out from a genome's arrangement
playing a role like that of sequence motifs. But not every biological property is a value inherited
position by position, and not every part of a simulation needs to be reconstructable.

**Record the information needed to reconstruct the properties of interest, rather than necessarily
recording those properties on every genome. Store or index only what helps the computation at
hand.**
