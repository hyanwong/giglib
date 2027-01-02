"""
Convert between GIGs with insertions and deletions (indels), and tree sequences whose
coordinates are those of a multiple sequence alignment. Other structural variants, such
as inversions and duplications, can't be represented in a tree sequence this way.

This module is experimental: see :ref:`sec_tools`. Discussion: :issue:`139` and
:issue:`194`.

**Representation.** A tree sequence cannot represent changes in the coordinate system,
but insertions and deletions (indels) can be "hacked" into one by giving it the
coordinates of an alignment, which act as *reference coordinates* shared by all the
genomes. (These are often called the "columns" of an alignment, but giglib avoids that
term, so as not to confuse them with the columns of its tables.) A gap in a genome is
represented by the character ``-``. Each site can span several reference coordinates,
given by the length of its alleles, which must all be the same length. So a deletion of
three bases can be a single mutation from ``ATCG`` to ``A---``, an insertion a mutation
from ``A---`` to ``ATCG`` (or ``ANNN`` if the inserted bases are unknown), and a SNP
within an indel region is simply another allele of the same site. No anchor base is
needed, but anchored (VCF-like) alleles also work. The genome of a node is then the
reference coordinates at which it does not have a gap, in order. As
:meth:`tskit:tskit.TreeSequence.alignments` cannot decode multi-character alleles, this
module provides :func:`alignments` (using :func:`split_sites`).

**Tree sequence to GIG** (:func:`from_tree_sequence`). Each node's positions are the
reference coordinates at which it does not have a gap. Each edge becomes iedges over the
runs of reference coordinates that both the child and the parent have, breaking only
where exactly one of them has a gap. Positions that only the child has are inserted
positions, with no parent, and their bases come from mutations above the child: every
inserted position has one (``N`` if the base is unknown), as required by
:ref:`sec_design_insertions`. Where a node is not in a tree, it follows the gaps of the
ancestral state, so that its positions stay in the same coordinates as those of the
roots. Sites must not overlap, must not extend beyond the end of the sequence, and the
reference coordinates of a site must all be in the same tree (a site's mutations belong
to the tree at its position).

**GIG to tree sequence** (:func:`to_tree_sequence`). The roots of the GIG must share
coordinates, which give the *root coordinates*. Each position inherited through an iedge
takes its parent's reference coordinate. A run of positions with no parent could be the
root of one of a tree sequence's trees (colinear with the other genomes) or an insertion
(needing new reference coordinates), and only the iedges either side of it can tell: it
fills the root coordinates between them, and any excess positions get *inserted
coordinates*. A run at the start or end of a genome is bounded by its children, where
they inherit it next to other material. Reference coordinates are ordered by sortable
keys: the root coordinate ``x`` has key ``(x,)``, and positions inserted by a node get
keys between those of the positions either side (e.g. ``(x, u, i)`` for the ``i``-th
position inserted by node ``u`` after ``x``), so that nested insertions sort within their
parent insertion, and independent insertions at the same place are ordered by node ID.
Each iedge becomes an edge over the reference coordinates of its positions, and those
that a node lacks (deletions, and other nodes' insertions) are covered by extending an
edge, so that the node inherits a gap there. Each maximal run of reference coordinates
in a tree where any node has a gap becomes one site, other reference coordinates with a
known base become sites with single-character alleles, and there is one mutation above
each node whose string differs from its parent's. See :func:`to_tree_sequence` for the
details.

**Round trips, and what is lost.** Converting a tree sequence to a GIG and back gives
the same haplotypes (the alignments with their gaps removed), but not necessarily the
same reference coordinates or sites: reference coordinates at which every genome has a
gap are dropped, independent insertions at the same place may be ordered differently,
sites without gaps that span several reference coordinates (blocks of SNPs) are split,
and anchor bases are dropped. For a tree sequence without indels, the alignments are the
same. Converting a GIG to a tree sequence and back gives the same haplotypes, but
missing data (positions with no parent and no mutation) can come back as unknown bases
(the allele ``N``).

For a GIG with rearrangements that are not colinear, a tree sequence can keep the
sequences, but not the homology between bases:

- an in-place inversion could become a reverse-complemented allele over the same
  reference coordinates (``AACG`` to ``CGTT``), which converts back to substitutions;
- a duplicated copy could become inserted coordinates with known bases, which converts
  back to an insertion unrelated to the original copy;
- a translocation within a chromosome could become a deletion and an insertion;
- several chromosomes could become one tree sequence per chromosome.

Conversion to a tree sequence raises an error for rearrangements that are not colinear,
so that no information is silently lost. An option (e.g. ``rearrangements="as_indels"``)
could later encode them as above.

**Microsatellites.** A change in the number of repeats at a microsatellite is an indel,
of whole repeat units. msprime's microsatellite mutation models (``msprime.SMM``,
``msprime.TPM`` and ``msprime.EL2``) record it differently, as a single site whose alleles
are numbers of repeats (e.g. ``"3"``). With the ``microsatellites`` option of
:func:`from_tree_sequence`, such sites are converted like other indels: each is given room
for the largest number of repeats at it, and its alleles are written out as repeats and gaps.
The repeat units of each microsatellite are homologous: those with no recorded parent are
copies of a single unit, in a node at time +inf (its *microsatellite repeat ancestor*), so gained repeats are
copies, rather than insertions of unrelated sequence. The other sites of the tree sequence
can be ordinary indels (or SNPs), so a tree sequence can have both. Which sites are
microsatellites must be given, as their alleles can't be told apart from e.g. the ``"0"`` and
``"1"`` of msprime's binary model.
"""

import bisect

import numpy as np
import tskit

import giglib
from giglib import provenance

GAP = "-"
UNKNOWN = "N"
_MISSING = "\0"  # (for missing data when converting to a tree sequence: not a valid allele)


def split_sites(ts):
    """
    Return a copy of a tree sequence in which each site whose alleles have more than one
    character is split into one site per reference coordinate, with single-character alleles.
    Each mutation becomes one mutation for each reference coordinate at which its derived
    state differs from the previous state, at the same node and with the same time and
    metadata. The genotypes of every node at each reference coordinate are unchanged.

    :param tskit.TreeSequence ts: A tree sequence whose sites satisfy the requirements of
        :func:`from_tree_sequence`.
    :return: The tree sequence, with single-character alleles
    :rtype: tskit.TreeSequence
    """
    _check_sites(ts, _Sites(ts))
    tables = ts.dump_tables()
    tables.sites.clear()
    tables.mutations.clear()
    derived_state = {}
    for tree in ts.trees():
        for site in tree.sites():
            position = int(site.position)
            site_ids = [
                tables.sites.add_row(position=position + j, ancestral_state=char, metadata=site.metadata)
                for j, char in enumerate(site.ancestral_state)
            ]
            for mutation in site.mutations:
                previous = site.ancestral_state if mutation.parent == tskit.NULL else derived_state[mutation.parent]
                derived_state[mutation.id] = mutation.derived_state
                # A mutation above an isolated node establishes its state at every
                # reference coordinate (otherwise unchanged ones would be missing data)
                isolated = _is_isolated(tree, mutation.node)
                for site_id, char, previous_char in zip(site_ids, mutation.derived_state, previous):
                    if isolated or char != previous_char:
                        tables.mutations.add_row(
                            site=site_id,
                            node=mutation.node,
                            derived_state=char,
                            time=mutation.time,
                            metadata=mutation.metadata,
                        )
    tables.sort()
    tables.build_index()
    tables.compute_mutation_parents()
    return tables.tree_sequence()


def alignments(ts, *, missing_data_character=None):
    """
    Return the alignment of each sample in a tree sequence, as a list of strings, one
    per sample, each with one character per reference coordinate (i.e. of length
    ``ts.sequence_length``). Unlike :meth:`tskit:tskit.TreeSequence.alignments`, sites
    can have alleles of more than one character (all of the same length), each covering
    the corresponding number of reference coordinates, starting at the site's position.
    This is done by splitting the sites into single-character sites (see
    :func:`split_sites`), and using
    :meth:`tskit:tskit.TreeSequence.alignments`.

    :param tskit.TreeSequence ts: A tree sequence whose sites satisfy the requirements of
        :func:`from_tree_sequence`.
    :param str missing_data_character: The character for missing data, including
        reference coordinates not covered by any site (default: ``N``).
    :return: A list of strings, one for each sample, in the order of ``ts.samples()``.
    :rtype: list(str)
    """
    if missing_data_character is None:
        missing_data_character = UNKNOWN
    split = split_sites(ts)
    # tskit does not allow alleles to equal the missing data character, but an allele
    # can be N (e.g. an unknown inserted base). So use a placeholder character that is
    # not an allele, and replace it afterwards.
    used = set(split.tables.sites.ancestral_state.tobytes()) | set(split.tables.mutations.derived_state.tobytes())
    placeholder = next(chr(c) for c in range(1, 128) if c not in used)
    # Pass a reference sequence of placeholders, so that positions without sites are always
    # missing data (otherwise tskit would use any reference sequence in the tree sequence)
    reference = placeholder * int(ts.sequence_length)
    return [
        row.replace(placeholder, missing_data_character)
        for row in split.alignments(missing_data_character=placeholder, reference_sequence=reference)
    ]


class _Sites:
    """
    The sites and mutations of a tree sequence, read once from the columns of its tables
    (rather than as tskit objects, one per site and mutation, which is much slower), as
    lists indexed by site or mutation ID. Site positions must be integers.
    """

    def __init__(self, ts):
        tables = ts.tables
        position = tables.sites.position
        if np.any(position != np.floor(position)):
            raise ValueError("Site positions must be integers")
        self.position = position.astype(np.int64).tolist()
        self.ancestral_state = tskit.unpack_strings(tables.sites.ancestral_state, tables.sites.ancestral_state_offset)
        mutations = tables.mutations
        # Mutations are ordered by site, so those of each site are a range of IDs
        bounds = np.searchsorted(mutations.site, np.arange(len(position) + 1)).tolist()
        self.mutations = [range(start, end) for start, end in zip(bounds[:-1], bounds[1:])]
        self.node = mutations.node.tolist()
        self.parent = mutations.parent.tolist()
        # The times of the mutations, with None for unknown times
        known = ~tskit.is_unknown_time(mutations.time)
        self.time = [time if is_known else None for time, is_known in zip(mutations.time.tolist(), known.tolist())]
        self.derived_state = tskit.unpack_strings(mutations.derived_state, mutations.derived_state_offset)
        self._ts = ts
        self._metadata_column_empty = len(mutations.metadata) == 0
        self._metadata_schema = mutations.metadata_schema

    def metadata(self, mutation):
        schema = self._metadata_schema
        value = schema.decode_row(b"") if self._metadata_column_empty else self._ts.mutation(mutation).metadata
        return giglib.util.decode_tskit_metadata(value, schema)

    def alleles(self, site):
        return [self.ancestral_state[site], *(self.derived_state[m] for m in self.mutations[site])]


def _site_spans(ts, sites):
    """
    Return a list of (position, length) for each site, checking that all the alleles
    at a site have the same length
    """
    spans = []
    for site, position in enumerate(sites.position):
        lengths = {len(allele) for allele in sites.alleles(site)}
        if len(lengths) != 1:
            raise ValueError(f"Site {site}: all alleles must have the same length")
        length = lengths.pop()
        if length == 0:
            raise ValueError(f"Site {site}: alleles must not be empty")
        spans.append((position, length))
    return spans


def _check_sites(ts, sites):
    """
    Check that sites have alleles of a consistent length, do not overlap each other,
    do not extend beyond the end of the sequence, and do not cross a tree boundary.
    Return the (position, length) of each site.
    """
    spans = _site_spans(ts, sites)
    breakpoints = np.array(list(ts.breakpoints()))
    end = 0
    for site_id, (position, length) in enumerate(spans):
        if position < end:
            raise ValueError(f"Site {site_id} overlaps the previous site")
        end = position + length
        if end > ts.sequence_length:
            raise ValueError(f"Site {site_id} extends beyond the end of the sequence")
        # No tree boundary strictly inside the site
        i = np.searchsorted(breakpoints, position, side="right")
        if i < len(breakpoints) and breakpoints[i] < end:
            raise ValueError(
                f"Site {site_id} crosses a tree boundary at position {breakpoints[i]}: the reference "
                "coordinates of a site must all be in the same tree"
            )
    return spans


def _is_isolated(tree, u):
    return tree.parent(u) == tskit.NULL and tree.num_children(u) == 0


def from_tree_sequence(ts, *, microsatellites=None):
    """
    Create a GIG from a tree sequence whose coordinates are those of an alignment (the
    reference coordinates), with gaps represented by ``-`` (see the module description).
    Each node's genome consists of the reference coordinates at which the node does not
    have a gap, so the coordinates of nodes change wherever their alleles contain gaps.
    Each edge becomes one or more iedges, covering the reference coordinates that both
    the child and the parent have.

    Mutations become mutations above the same node, one for each reference coordinate
    at which the derived state differs from the previous state (a change to a gap is
    instead represented by the change in coordinates). As in
    :meth:`giglib.Graph.from_tree_sequence`, the ancestral state of each site becomes
    mutations above the roots of the local tree. An inserted base whose state is
    unknown (``N``) becomes a mutation to the allele ``N``: as in the tree sequence,
    this is an allele (the IUPAC code for any base), not missing data, so it is shown
    as ``N`` whatever ``missing_data_character`` is used. As in tskit, an
    isolated node (with no parent or children in a tree) that has no mutation at a site
    has an unknown state there (``N``, not a gap), while a mutation above an isolated
    node gives its state at every reference coordinate of the site.

    The haplotype of each sample in the resulting GIG is the alignment of that sample
    (see :func:`alignments`) with the gaps removed.

    With ``microsatellites``, the sites at the given positions are microsatellites, whose
    alleles are numbers of repeats (as made by msprime's microsatellite mutation models).
    Each is given room for the largest number of repeats at it (shifting the reference
    coordinates after it), and its alleles are written out as repeats and gaps, so that
    lost repeats become deletions. In the absence of a recorded history, all the repeat
    units of a microsatellite are taken to be copies of a single unit, so are homologous
    to each other: each microsatellite has an extra node, its *microsatellite repeat
    ancestor*, at time +inf, whose genome is a single unit, with the bases of the motif
    (added after the other nodes, in the order of the microsatellites). The units that have
    no parent (those of the roots, and those gained by mutation) inherit from it.
    Microsatellites with different origins (e.g. of ``AT`` and of ``AGT``) have different
    repeat ancestors, so their units aren't homologous to each other. So a microsatellite is
    defined by its repeat ancestor's mutations (the bases of its unit, recorded once) and by
    each genome's iedges (how many units it inherits); a change within a unit (e.g. an
    imperfect repeat) would be an ordinary mutation below the repeat ancestor. A
    microsatellite given by its unit length, rather than its motif, has repeats of unknown
    bases (``N``).

    :param tskit.TreeSequence ts: The tree sequence. Site positions must be integers.
        All the alleles at a site must have the same length, giving the number of
        reference coordinates covered by the site. Sites must not overlap, and the
        reference coordinates of a site must all be in the same tree.
    :param dict microsatellites: For each position of a site that is a microsatellite, its
        motif (e.g. ``"AT"``) or the length of its repeat unit (e.g. ``2``). Its alleles
        must be whole numbers. A position with no site (e.g. a microsatellite with no
        mutations, for which msprime makes no site) doesn't vary, so is left as it is, as
        ordinary sequence (default: None, for no microsatellites)
    :return: A GIG
    :rtype: giglib.Graph
    """
    if microsatellites:
        ts, expanded = _expand_microsatellites(ts, microsatellites)
        return _from_alignment_tree_sequence(ts, expanded)
    return _from_alignment_tree_sequence(ts)


class _NodeGaps:
    """
    The gaps of each node, during a sweep along the reference coordinates of a tree
    sequence (see :func:`_from_alignment_tree_sequence`), as needed to find the position in
    a node's genome of a reference coordinate: the coordinate, less the number of the node's
    gaps before it. Most nodes have the gaps of the ancestral states (as nodes that are not
    in a tree do), so these are recorded once, and for each node only its *offset*: how many
    more gaps it has before the current site than the ancestral states have.

    A node's gaps differ from its parent's only at a mutation above it, so the offsets are
    kept lazily, rather than for every node at every site (which would take time
    proportional to the number of sites times the number of nodes, and is too slow for
    large populations): a mutation adds the change in the number of gaps to ``pending`` at
    its node, meaning "to the node and every node below it". A node's offset is then the
    sum of ``pending - joined`` over its path to the root, where ``joined`` records the
    offset of the parent when the node joined it, so that it only gets what is added
    above it while it is there. Attaching or detaching a node keeps its offset unchanged,
    so finding an offset, or changing an edge, takes time proportional to the depth of the
    tree, and a mutation constant time. (This is the lazy propagation of updates to
    subtrees used, for example, in link-cut trees.)
    """

    def __init__(self, ts, sites):
        self.sites = sites
        self.parent = [tskit.NULL] * ts.num_nodes
        self.num_children = [0] * ts.num_nodes
        self.pending = [0] * ts.num_nodes
        self.joined = [0] * ts.num_nodes
        self.is_sample = [bool(flags & tskit.NODE_IS_SAMPLE) for flags in ts.tables.nodes.flags.tolist()]
        # The reference coordinates of the gaps of the ancestral states, in order
        self.ancestral_gaps = [
            position + j
            for position, state in zip(sites.position, sites.ancestral_state)
            for j, char in enumerate(state)
            if char == GAP
        ]
        # The roots of the tree: the nodes without a parent that have children, and (as in
        # tskit) the isolated samples, kept up to date as edges change
        self.roots_with_children = set()
        self.isolated_samples = {u for u in range(ts.num_nodes) if self.is_sample[u]}
        self.site = None
        self.mutation_state = {}
        self._gaps_before = {}  # for each allele at the current site, the gaps before each index

    def offset(self, u):
        """How many more gaps node ``u`` has than the ancestral states, before the current site"""
        total = 0
        while u != tskit.NULL:
            total += self.pending[u] - self.joined[u]
            u = self.parent[u]
        return total

    def attach(self, child, parent):
        self.joined[child] = self.offset(parent)
        self.parent[child] = parent
        self.num_children[parent] += 1
        self.roots_with_children.discard(child)
        self.isolated_samples.discard(child)
        self.isolated_samples.discard(parent)
        if self.parent[parent] == tskit.NULL:
            self.roots_with_children.add(parent)

    def detach(self, child):
        parent = self.parent[child]
        self.pending[child] += self.offset(parent) - self.joined[child]
        self.joined[child] = 0
        self.parent[child] = tskit.NULL
        self.num_children[parent] -= 1
        for u in (child, parent):
            if self.parent[u] == tskit.NULL:
                if self.num_children[u] > 0:
                    self.roots_with_children.add(u)
                else:
                    self.roots_with_children.discard(u)
                    if self.is_sample[u]:
                        self.isolated_samples.add(u)

    def roots(self):
        """The roots of the tree, in order of node ID"""
        return sorted(self.roots_with_children | self.isolated_samples)

    def is_isolated(self, u):
        return self.parent[u] == tskit.NULL and self.num_children[u] == 0

    def in_tree(self, u):
        # Isolated samples are roots of the tree, and other isolated nodes are not in it
        return not self.is_isolated(u) or self.is_sample[u]

    def set_site(self, site):
        """Move to ``site``: those before it must have been applied (with :meth:`apply_site`)"""
        self.site = site
        self.mutation_state = {}
        self._gaps_before = {}
        for mutation in self.sites.mutations[site]:  # later mutations are more recent
            self.mutation_state[self.sites.node[mutation]] = self.sites.derived_state[mutation]

    def state(self, u):
        """
        The allele of node ``u`` at the current site. As in tskit, an isolated node in the
        tree (a sample) with no mutation has an unknown state, all ``N`` (so with no gaps),
        rather than the ancestral state. A node that is not in the tree has the ancestral
        state's gaps (its bases are unrecorded, so only its gaps matter)
        """
        ancestral = self.sites.ancestral_state[self.site]
        if not self.in_tree(u):
            return ancestral
        v = u
        while v not in self.mutation_state:
            if self.parent[v] == tskit.NULL:
                return UNKNOWN * len(ancestral) if self.is_isolated(v) else ancestral
            v = self.parent[v]
        return self.mutation_state[v]

    def position(self, u, coordinate, state=None):
        """
        The position in the genome of node ``u`` of a reference coordinate (which it must
        not have a gap at): before the current site, or within it, given ``u``'s ``state``
        there
        """
        gaps = bisect.bisect_left(self.ancestral_gaps, coordinate) + self.offset(u)
        if state is not None:
            j = coordinate - self.sites.position[self.site]
            gaps += self.gaps_before(state, j) - self.gaps_before(self.sites.ancestral_state[self.site], j)
        return coordinate - gaps

    def gaps_before(self, allele, j):
        """
        The number of gaps in ``allele`` (at the current site) before index ``j``, counted
        once for each allele, so that a long allele with many breaks (e.g. a long deletion)
        takes time proportional to its length, not its square
        """
        if allele not in self._gaps_before:
            counts = [0]
            for char in allele:
                counts.append(counts[-1] + (char == GAP))
            self._gaps_before[allele] = counts
        return self._gaps_before[allele][j]

    def apply_site(self, states, roots):
        """
        Add the gaps of the current site to the offsets, given the ``states`` of the nodes
        in the tree with a mutation, and of their parents. Only these nodes, and isolated
        roots (samples, whose unknown state has no gaps), can differ from their parent (or,
        for a root, from the ancestral state)
        """
        ancestral_gaps = self.sites.ancestral_state[self.site].count(GAP)
        for u in roots:
            if self.is_isolated(u) and u not in self.mutation_state:
                self.pending[u] -= ancestral_gaps
        for u in self.mutation_state:
            if self.in_tree(u):
                parent = self.parent[u]
                parent_gaps = ancestral_gaps if parent == tskit.NULL else states[parent].count(GAP)
                self.pending[u] += states[u].count(GAP) - parent_gaps


def _from_alignment_tree_sequence(ts, expanded=None):
    # The conversion of from_tree_sequence(), once any microsatellites are written out
    # (``expanded`` gives, for each microsatellite's original position, its reference
    # coordinate and motif, as returned by _expand_microsatellites)
    if expanded is None:
        expanded = {}
    microsatellites = {coordinate: motif for coordinate, motif in expanded.values()}  # by coordinate
    original_position = {coordinate: position for position, (coordinate, _) in expanded.items()}
    sites = _Sites(ts)
    _check_sites(ts, sites)
    if int(ts.sequence_length) != ts.sequence_length:
        raise ValueError("The sequence length must be an integer")
    edges = ts.tables.edges
    if np.any(edges.left != np.floor(edges.left)) or np.any(edges.right != np.floor(edges.right)):
        raise ValueError("Edge coordinates must be integers")

    # Nodes and individuals (and checks on e.g. migrations) come from the standard
    # conversion of a copy of the tree sequence without its edges, sites and mutations
    bare = ts.dump_tables()
    bare.edges.clear()
    bare.mutations.clear()
    bare.sites.clear()
    tables = giglib.Tables.from_tree_sequence(bare.tree_sequence(), record_provenance=False)
    repeat_ancestors = _add_microsatellite_repeat_ancestors(tables, microsatellites, original_position)

    # A single sweep along the reference coordinates, tree by tree and site by site. Each
    # edge becomes iedges, which must break where exactly one of the child and parent has a
    # gap (an insertion or deletion between them): only at a site where the child has a
    # mutation. Reference coordinates where both have a gap are not in either genome, so
    # don't need a break. The iedge being built for each child in the tree is in
    # ``current``, as the positions at which it starts in the child and in the parent.
    gaps = _NodeGaps(ts, sites)
    current = {}

    def end_iedge(child, parent, child_right, parent_right):
        child_left, parent_left = current[child]
        assert child_right - child_left == parent_right - parent_left
        if child_right > child_left:
            tables.iedges.add_row(
                child,
                parent,
                child_left=child_left,
                child_right=child_right,
                parent_left=parent_left,
                parent_right=parent_right,
            )

    for interval, edges_out, edges_in in ts.edge_diffs():
        x = int(interval.left)
        for edge in edges_out:
            end_iedge(edge.child, edge.parent, gaps.position(edge.child, x), gaps.position(edge.parent, x))
            del current[edge.child]
            gaps.detach(edge.child)
        for edge in edges_in:
            gaps.attach(edge.child, edge.parent)
            current[edge.child] = (gaps.position(edge.child, x), gaps.position(edge.parent, x))
        roots = None
        for site in _site_ids(interval, sites):
            if roots is None:
                roots = gaps.roots()
            gaps.set_site(site)
            position = sites.position[site]
            ancestral = sites.ancestral_state[site]
            has_gaps = position in microsatellites or any(GAP in allele for allele in sites.alleles(site))
            # The states needed at a site with gaps: of the roots, and of the nodes in the
            # tree with a mutation, and their parents
            states = {}
            if has_gaps:
                mutated = [u for u in gaps.mutation_state if gaps.in_tree(u)]
                for u in roots + mutated + [gaps.parent[u] for u in mutated]:
                    if u != tskit.NULL and u not in states:
                        states[u] = gaps.state(u)
                for u in mutated:
                    parent = gaps.parent[u]
                    if parent == tskit.NULL:
                        continue
                    for j, (char, parent_char) in enumerate(zip(states[u], states[parent])):
                        if (char == GAP) != (parent_char == GAP):
                            coordinate = position + j
                            end_iedge(
                                u,
                                parent,
                                gaps.position(u, coordinate, states[u]),
                                gaps.position(parent, coordinate, states[parent]),
                            )
                            current[u] = (
                                gaps.position(u, coordinate + 1, states[u]),
                                gaps.position(parent, coordinate + 1, states[parent]),
                            )
            if position in microsatellites:
                _add_unparented_units(
                    tables, gaps, states, roots, position, microsatellites[position], repeat_ancestors
                )
            else:
                _add_site_mutations(tables, gaps, states if has_gaps else None, roots, site, ancestral)
            if has_gaps:
                gaps.apply_site(states, roots)
    for child in sorted(current):
        end = int(ts.sequence_length)
        parent = gaps.parent[child]
        end_iedge(child, parent, gaps.position(child, end), gaps.position(parent, end))

    tables.sort()
    # These properties follow from those of the tree sequence's edges
    tables.iedges.set_bitflag(
        giglib.ValidityFlags.IEDGES_INTEGERS
        | giglib.ValidityFlags.IEDGES_INTERVALS
        | giglib.ValidityFlags.IEDGES_FOR_CHILD_NONOVERLAPPING
        | giglib.ValidityFlags.IEDGES_PARENT_OLDER_THAN_CHILD
        | giglib.ValidityFlags.IEDGES_SAME_CHILD_PARENT_FOR_EDGE
        | giglib.ValidityFlags.IEDGES_CHILD_INTERVAL_POSITIVE
    )
    # A record of this conversion (the tree sequence's own records were copied by the standard one)
    motifs = {position: motif for position, (_, motif) in expanded.items()}
    parameters = {"command": "indels.from_tree_sequence", "microsatellites": motifs or None}
    tables.provenances.add_row(provenance.make_record(parameters))
    return tables.graph()


def _add_site_mutations(tables, gaps, states, roots, site, ancestral):
    """
    The mutations of a site (other than a microsatellite), one per changed position that
    the node has (a change to a gap is instead represented by the change in coordinates).
    At a site with gaps, ``states`` gives the states of the roots and of the nodes with a
    mutation (the states of others are found as needed); at a site without, it is None
    """
    sites = gaps.sites
    position = sites.position[site]

    def state(u):
        if states is None:
            return None  # no gaps, so positions within the site are those at its start
        return states[u] if u in states else gaps.state(u)

    def has_gap(u, j):
        return states is not None and state(u)[j] == GAP

    # Ancestral states first, so that they precede other mutations after sorting
    for root in roots:
        if gaps.is_isolated(root):
            continue
        for j, char in enumerate(ancestral):
            if char in (GAP, UNKNOWN) or has_gap(root, j):
                continue
            tables.mutations.add_row(root, gaps.position(root, position + j, state(root)), char)
    for mutation in sites.mutations[site]:
        node, parent = sites.node[mutation], sites.parent[mutation]
        derived_state = sites.derived_state[mutation]
        previous = ancestral if parent == tskit.NULL else sites.derived_state[parent]
        # A mutation above an isolated node establishes its state at every position
        isolated = gaps.is_isolated(node)
        for j, (char, previous_char) in enumerate(zip(derived_state, previous)):
            if char == GAP or (char == previous_char and not isolated):
                continue
            if has_gap(node, j):
                continue  # deleted by a later mutation above the same node
            tables.mutations.add_row(
                node,
                gaps.position(node, position + j, state(node)),
                char,
                time=sites.time[mutation],
                metadata=sites.metadata(mutation),
            )


def _add_unparented_units(tables, gaps, states, roots, position, motif, repeat_ancestors):
    """
    Add an iedge from each repeat unit of the microsatellite at reference coordinate
    ``position`` (with the given ``motif``) that has no parent to its repeat ancestor
    (see :func:`_add_microsatellite_repeat_ancestors`), given the ``states`` of the roots
    and of the nodes in the tree with a mutation, and their parents. These units are all the
    units of a root, and the units that a node has beyond those of its parent (gained by
    mutation). An isolated node (a root with no children) is like a root if it has a
    mutation at the site, which gives its number of repeats, but otherwise its state is
    unknown, so it has no units to connect. Repeats are written out before the gaps (see
    :func:`_expand_microsatellites`), so a node's units are the first ones.
    """
    unit = len(motif)

    def num_units(u):
        return (len(states[u]) - states[u].count(GAP)) // unit

    nodes = [u for u in roots if not gaps.is_isolated(u) or u in gaps.mutation_state]
    nodes += [u for u in gaps.mutation_state if gaps.in_tree(u) and gaps.parent[u] != tskit.NULL]
    for u in nodes:
        parent = gaps.parent[u]
        first = 0 if parent == tskit.NULL else num_units(parent)
        for k in range(first, num_units(u)):
            child_left = gaps.position(u, position + k * unit, states[u])
            tables.iedges.add_row(
                u,
                repeat_ancestors[position],
                child_left=child_left,
                child_right=child_left + unit,
                parent_left=0,
                parent_right=unit,
            )


def _add_microsatellite_repeat_ancestors(tables, microsatellites, original_position):
    """
    Add a *microsatellite repeat ancestor* for each microsatellite, in order: a node at time
    +inf whose genome is a single repeat unit, with the bases of its motif (if known), and
    return the node of each, by reference coordinate. Each repeat unit with no parent
    inherits from its microsatellite's repeat ancestor (see :func:`_add_unparented_units`),
    so that all the units of a microsatellite are homologous: in the absence of a recorded
    history, they are taken to be copies of a single unit. Its metadata records the unit as
    an *anchored feature* (see :func:`giglib.tools.annotations.anchored`), e.g.
    ``{"microsatellites": [{"left": 0, "right": 2, "position": 200, "motif": "AT",
    "unit_length": 2}]}``, where ``position`` is that of the microsatellite's site in the
    original tree sequence (as given to :func:`from_tree_sequence`), and the motif is all
    ``N`` if only the unit length was given. So a microsatellite's units in any genome are
    the positions descending from its repeat ancestor
    (:func:`giglib.tools.annotations.descent`).
    """
    repeat_ancestors = {}
    for coordinate in sorted(microsatellites):
        motif = microsatellites[coordinate]
        unit = {
            "left": 0,
            "right": len(motif),
            "position": original_position[coordinate],
            "motif": motif,
            "unit_length": len(motif),
        }
        metadata = {"microsatellites": [unit]}
        repeat_ancestors[coordinate] = tables.nodes.add_row(np.inf, metadata=metadata)
        for j, char in enumerate(motif):
            if char != UNKNOWN:
                tables.mutations.add_row(repeat_ancestors[coordinate], j, char)
    return repeat_ancestors


def _site_ids(interval, sites):
    """The IDs of the sites in an interval, e.g. of a tree (sites are ordered by position)"""
    left, right = interval
    return range(bisect.bisect_left(sites.position, left), bisect.bisect_left(sites.position, right))


def to_tree_sequence(gig, *, infinite_time=None):
    """
    Convert a GIG with insertions and deletions to a tree sequence whose coordinates are
    those of an alignment (the reference coordinates), with gaps represented by ``-``
    (see the module description). This is the reverse of :func:`from_tree_sequence`: the
    haplotype of each sample in the GIG is its alignment in the tree sequence (see
    :func:`alignments`) with the gaps removed, with missing data as ``N``.

    The reference coordinates are placed as follows. The roots of the GIG must share
    coordinates (e.g. as for a GIG converted from a tree sequence), which give the *root
    coordinates*. Each position inherited through an iedge takes the reference
    coordinate of its parent. A run of positions with no parent fills the root
    coordinates between the positions either side of it, so that it is colinear with the
    other genomes (as at the root of one of a tree sequence's trees). Only the positions
    in excess of the available root coordinates get *inserted coordinates*, placed at the
    end of the run. A run at the start or end of a genome is only bounded on one side,
    so is taken to be colinear, unless a child inherits it next to material that it would
    overlap, in which case it is bounded by that material.

    Each iedge becomes an edge over the reference coordinates of its positions. A node's
    positions with no parent have no edge, so the node is a root there. The reference
    coordinates that a node lacks (e.g. deleted positions, or other nodes' inserted
    positions) are covered by extending the edge to their left (or, before the first
    edge, to their right), so that the node inherits a gap there. Those after the last
    position of a node that is not a sample are not covered, as the end of its genome
    may simply be unrecorded. Each maximal run of reference coordinates, within a tree, in
    which any node has a gap becomes one site. Other reference coordinates become sites
    with single-character alleles if any node has a known base (including the allele
    ``N``). There is one mutation above each node whose string at a site differs from its
    parent's (or, for a root, from the ancestral state, which is the string of the first
    root that has children), with unknown times. An isolated sample (e.g. at its
    positions with no parent, if it has no children) is missing data in a tree sequence
    unless it has a mutation, so it has one wherever any of its states are known.

    Positions with no parent and no mutation are missing data, and become ``N``. This can
    convert back as an ``N`` allele: e.g. at a node that is the root of a tree, an
    ``N`` that differs from the ancestral state needs a mutation, which
    :func:`from_tree_sequence` reads as an unknown base, not missing data.

    This is a first version, which requires the iedges and mutations to be on a single
    chromosome, with no inversions, alleles of a single character other than ``-`` (so
    deletions must be represented by iedges, not by gap alleles), and each node's
    positions to be in the same order as the reference coordinates of its ancestors (so
    no duplications or translocations). The time taken is proportional to the number of
    reference coordinates times the number of nodes.

    :param giglib.Graph gig: The GIG
    :param float infinite_time: The time given in the tree sequence to nodes whose time
        is infinite, as for :meth:`giglib.Graph.to_tree_sequence` (default: ``None``,
        raising an error if there are any such nodes)
    :return: A tree sequence
    :rtype: tskit.TreeSequence
    :raises ValueError: If the GIG cannot be converted
    """
    chromosome = _single_chromosome(gig)
    for ie in gig.iedges:
        if ie.is_inversion():
            raise ValueError(f"Cannot convert iedge {ie.id} to a tree sequence: inversions are not supported")
    for m in gig.mutations:
        if m.is_mark():
            continue  # (marks change no base, so are left out, as by haplotype())
        if len(m.derived_state) != 1 or m.derived_state in (GAP, _MISSING):
            raise ValueError(
                f"Cannot convert mutation {m.id} to a tree sequence: alleles must be a single character, "
                f"and not {GAP!r} (deletions must be represented by iedges), not {m.derived_state!r}"
            )
    keys = _reference_keys(gig, chromosome)
    all_keys = sorted({key for node_keys in keys for key in node_keys})
    if len(all_keys) == 0:
        raise ValueError("Cannot convert a GIG with no positions to a tree sequence")
    coordinate_of_key = {key: coordinate for coordinate, key in enumerate(all_keys)}
    coordinates = [[coordinate_of_key[key] for key in node_keys] for node_keys in keys]
    reference_length = len(all_keys)

    tables = gig._tskit_tables(reference_length, infinite_time)
    parameters = {"command": "indels.to_tree_sequence", "infinite_time": infinite_time}
    tables.provenances.add_row(record=provenance.make_record(parameters))
    _add_alignment_edges(gig, tables, coordinates, reference_length)
    tables.sort()
    tables.build_index()
    _add_alignment_sites(gig, tables, coordinates, reference_length, chromosome)
    tables.sort()
    tables.build_index()
    tables.compute_mutation_parents()
    return tables.tree_sequence()


def _single_chromosome(gig):
    iedges, mutations = gig.tables.iedges, gig.tables.mutations
    chromosomes = set(iedges.child_chromosome.tolist()) | set(iedges.parent_chromosome.tolist())
    chromosomes |= set(mutations.chromosome.tolist())
    if len(chromosomes) > 1:
        raise ValueError("Cannot convert to a tree sequence: iedges and mutations must all be on one chromosome")
    return chromosomes.pop() if chromosomes else 0


def _reference_keys(gig, chromosome):
    """
    Return, for each node, a list giving a sortable key for the reference coordinate of
    each of its positions. The root coordinate ``x`` has the key ``(x,)``, and inserted
    positions get keys between those of their neighbours (see :func:`_inserted_keys`).

    A run of positions with no parent at the start or end of the genome of a node that
    has parents is only bounded on one side, so is taken to be colinear with the root
    coordinates, unless the children show otherwise: if a child inherits the end of such
    a run, followed by material that must come after it, but that the run would overlap,
    the run is bounded by that material (and similarly for the start of a run), and the
    keys are found again.
    """
    bounds = {}  # (node, run start): (lowest first root coordinate, highest end)
    while True:
        try:
            return _assign_reference_keys(gig, chromosome, bounds)
        except _OrderConflictError as conflict:
            if not conflict.tighten(bounds):
                u, x = conflict.node, conflict.position
                raise ValueError(
                    f"Cannot convert to a tree sequence: the positions of node {u} are not in the same "
                    f"order as the reference coordinates of its ancestors at position {x}: e.g. a "
                    "duplication or translocation, or roots that do not share coordinates"
                ) from None


class _OrderConflictError(Exception):
    """
    The keys of positions ``position - 1`` and ``position`` of ``node`` are not in
    increasing order. ``origins`` gives, for each, the run of positions with no parent
    (in an ancestor) that the key came from, if that run is open at one end.
    """

    def __init__(self, node, position, keys, origins):
        self.node, self.position, self.keys, self.origins = node, position, keys, origins

    def tighten(self, bounds):
        """
        Tighten the bounds of an open run so that the two keys can be in order, returning
        False if neither key came from such a run (or its bounds can't be tightened)
        """
        (before, after), (before_origin, after_origin) = self.keys, self.origins
        if before_origin is not None and before_origin["open_end"]:
            # The run must end before the key after it
            end = after[0] if len(after) == 1 else after[0] + 1
            if end < before_origin["end"]:
                first, _ = bounds.get(before_origin["run"], (0, end))
                bounds[before_origin["run"]] = (first, end)
                return True
        if after_origin is not None and after_origin["open_start"]:
            # The run must start after the key before it
            first = before[0] + 1
            if first > after_origin["first"]:
                _, end = bounds.get(after_origin["run"], (first, float("inf")))
                bounds[after_origin["run"]] = (first, end)
                return True
        return False


def _inserted_keys(left, right, u, num):
    """
    Return ``num`` increasing keys for positions inserted by node ``u``, strictly between
    the keys ``left`` and ``right`` (``right`` may be None, for the end of a genome).
    They follow ``left`` (as ``left + (u, i)``), unless that would not come before
    ``right``, e.g. when ``right`` is an ancestor's insertion just after ``left``: then
    they come just before ``right``.
    """
    after_left = [(*left, u, i) for i in range(num)]
    if right is None or after_left[-1] < right:
        return after_left
    before_right = [(*right[:-1], right[-1] - 1, u, i) for i in range(num)]
    assert left < before_right[0]
    assert before_right[-1] < right
    return before_right


def _assign_reference_keys(gig, chromosome, bounds):
    num_nodes = len(gig.nodes)
    lengths = [gig.sequence_length(u, chromosome=chromosome) for u in range(num_nodes)]
    above = [list(gig.iedges_for_child(u, chromosome=chromosome)) for u in range(num_nodes)]
    # The limit for runs at the end of a genome (unless the children show otherwise)
    limit = max(lengths, default=0)
    keys = [None] * num_nodes
    origins = [None] * num_nodes  # the open run (if any) that each position's key came from
    # Parents are older than their children, so their keys are found first
    for u in sorted(range(num_nodes), key=lambda u: -gig.nodes[u].time):
        node_keys = [None] * lengths[u]
        node_origins = [None] * lengths[u]
        for ie in above[u]:
            for x in range(ie.child_left, ie.child_right):
                node_keys[x] = keys[ie.parent][x - ie.child_left + ie.parent_left]
                node_origins[x] = origins[ie.parent][x - ie.child_left + ie.parent_left]
        # Runs of positions with no parent
        x = 0
        while x < lengths[u]:
            if node_keys[x] is not None:
                x += 1
                continue
            start = x
            while x < lengths[u] and node_keys[x] is None:
                x += 1
            left = node_keys[start - 1] if start > 0 else None
            right = node_keys[x] if x < lengths[u] else None
            # The root coordinates between the keys either side: (y,) with left < (y,)
            # < right. An inserted key (z, ...) sorts after (z,) but before (z + 1,).
            first = 0 if left is None else left[0] + 1
            if right is None:
                end = limit
            else:
                end = right[0] if len(right) == 1 else right[0] + 1
            lowest_first, highest_end = bounds.get((u, start), (first, end))
            first, end = max(first, lowest_first), min(end, highest_end)
            num_root = max(0, min(x - start, end - first))
            for i in range(num_root):
                node_keys[start + i] = (first + i,)
            base = node_keys[start + num_root - 1] if num_root > 0 else left
            if base is None:
                base = (first - 1,)  # (inserted before the first root coordinate)
            num_inserted = x - start - num_root
            if num_inserted > 0:
                node_keys[start + num_root : x] = _inserted_keys(base, right, u, num_inserted)
            # A run in a node with parents that is open at one end can be bounded by the
            # children. The roots' positions are fixed: they define the root coordinates.
            if (left is None or right is None) and len(above[u]) > 0:
                origin = {"run": (u, start), "open_start": left is None, "open_end": right is None}
                origin.update(first=first, end=end)
                for y in range(start, x):
                    node_origins[y] = origin
        for x in range(1, lengths[u]):
            if not node_keys[x - 1] < node_keys[x]:
                raise _OrderConflictError(
                    u, x, (node_keys[x - 1], node_keys[x]), (node_origins[x - 1], node_origins[x])
                )
        keys[u], origins[u] = node_keys, node_origins
    return keys


def _add_alignment_edges(gig, tables, coordinates, reference_length):
    """
    Add an edge for each iedge, over the reference coordinates of its positions, and
    extend edges over the reference coordinates that the child lacks
    """
    for u in range(len(gig.nodes)):
        parent_of = [tskit.NULL] * reference_length
        own = [False] * reference_length
        for coordinate in coordinates[u]:
            own[coordinate] = True
        has_parents = False
        for ie in gig.iedges_for_child(u):
            for x in range(ie.child_left, ie.child_right):
                parent_of[coordinates[u][x]] = ie.parent
                has_parents = True
        if not has_parents:
            continue
        # Reference coordinates that the node lacks take the parent of the nearest one to
        # their left with a parent (or, before the first, to their right). Those after the
        # node's last position are only lacked by a sample, whose genome is complete: for
        # other nodes, the end of the genome may simply be unrecorded.
        end = reference_length if gig.nodes[u].is_sample() else coordinates[u][-1] + 1
        last = tskit.NULL
        for coordinate in range(end):
            if parent_of[coordinate] != tskit.NULL:
                last = parent_of[coordinate]
            elif not own[coordinate]:
                parent_of[coordinate] = last
        first = next(p for p in parent_of if p != tskit.NULL)
        for coordinate in range(reference_length):
            if parent_of[coordinate] != tskit.NULL:
                break
            if not own[coordinate]:
                parent_of[coordinate] = first
        # Merge runs of reference coordinates with the same parent into edges
        start = 0
        for coordinate in range(1, reference_length + 1):
            if coordinate == reference_length or parent_of[coordinate] != parent_of[start]:
                if parent_of[start] != tskit.NULL:
                    tables.edges.add_row(left=start, right=coordinate, parent=parent_of[start], child=u)
                start = coordinate


def _add_alignment_sites(gig, tables, coordinates, reference_length, chromosome):
    """
    Add sites and mutations, given the edges, from each node's state at each reference
    coordinate. Missing data (``None``) is kept distinct from the allele ``N`` until the
    alleles are written, as only known states (including ``N``) need sites, and mutations
    above isolated samples.
    """
    missing = _MISSING  # (alleles are checked not to be this)
    states = []
    for u in range(len(gig.nodes)):
        row = [GAP] * reference_length
        length = len(coordinates[u])
        if length > 0:
            haplotype = gig.haplotype(u, chromosome=chromosome, right=length, missing_data_character=missing)
            for coordinate, char in zip(coordinates[u], haplotype):
                row[coordinate] = None if char == missing else char
        states.append(row)

    def known(states_here):
        return any(state is not None for state in states_here)

    ts = tables.tree_sequence()
    for tree in ts.trees():
        nodes = list(tree.nodes(order="preorder"))
        roots = [u for u in tree.roots if tree.num_children(u) > 0] or list(tree.roots)
        left, right = int(tree.interval.left), int(tree.interval.right)
        coordinate = left
        while coordinate < right:
            if any(states[u][coordinate] == GAP for u in nodes):
                end = coordinate
                while end < right and any(states[u][end] == GAP for u in nodes):
                    end += 1
            elif known(states[u][coordinate] for u in nodes):
                end = coordinate + 1
            else:
                coordinate += 1  # every node's state is missing: no site needed
                continue
            strings = {u: "".join(UNKNOWN if c is None else c for c in states[u][coordinate:end]) for u in nodes}
            ancestral_state = strings[roots[0]]
            site = tables.sites.add_row(position=coordinate, ancestral_state=ancestral_state)
            for u in nodes:
                parent = tree.parent(u)
                if parent == tskit.NULL and tree.num_children(u) == 0:
                    # An isolated sample is missing data unless it has a mutation, whatever
                    # the ancestral state, so needs one unless its states are all missing
                    if known(states[u][coordinate:end]):
                        tables.mutations.add_row(site=site, node=u, derived_state=strings[u])
                    continue
                previous = ancestral_state if parent == tskit.NULL else strings[parent]
                if strings[u] != previous:
                    tables.mutations.add_row(site=site, node=u, derived_state=strings[u])
            coordinate = end


def _expand_microsatellites(ts, microsatellites):
    """
    The tree sequence with its microsatellite sites (see :func:`from_tree_sequence`)
    written out as repeats and gaps, and, for each microsatellite position, its reference
    coordinate in the result and its repeat unit (motif)
    """
    sites = _Sites(ts)
    units = {}
    for position, motif in microsatellites.items():
        units[int(position)] = "N" * motif if isinstance(motif, (int, np.integer)) else motif
    site_at = {position: site for site, position in enumerate(sites.position)}
    # A microsatellite with no site (e.g. with no mutations, as msprime only makes sites
    # where there are) doesn't vary, so is left as ordinary sequence
    units = {position: unit for position, unit in units.items() if position in site_at}
    # The room for each microsatellite: its largest number of repeats
    span = {}
    for position, unit in units.items():
        states = sites.alleles(site_at[position])
        if not all(state.isdigit() for state in states):
            raise ValueError(f"The alleles of the microsatellite at {position} must be numbers of repeats")
        span[position] = len(unit) * max(int(state) for state in states)
    positions = sorted(units)
    # A position moves right by the extra room (span - 1) of every microsatellite before it
    shift_after = np.cumsum([0] + [span[p] - 1 for p in positions])
    sorted_positions = np.array(positions)

    def new_position(x):
        # x can be a position or an array of them: searchsorted gives the number of
        # microsatellites before each
        return x + shift_after[np.searchsorted(sorted_positions, x)]

    def written_out(position, state):
        if position not in units:
            return state
        repeats = units[position] * int(state)
        return repeats + "-" * (span[position] - len(repeats))

    tables = ts.dump_tables()
    tables.sequence_length = int(new_position(int(ts.sequence_length)))
    edges = tables.edges
    edges.set_columns(
        left=new_position(edges.left), right=new_position(edges.right), parent=edges.parent, child=edges.child
    )
    # The sites and mutations, with their states written out (and without metadata),
    # set as whole columns
    mutation_position = [sites.position[site] for site in tables.mutations.site.tolist()]
    ancestral_state, ancestral_state_offset = tskit.pack_strings(
        [written_out(position, state) for position, state in zip(sites.position, sites.ancestral_state)]
    )
    derived_state, derived_state_offset = tskit.pack_strings(
        [written_out(position, state) for position, state in zip(mutation_position, sites.derived_state)]
    )
    tables.sites.set_columns(
        position=new_position(np.array(sites.position, dtype=np.float64)),
        ancestral_state=ancestral_state,
        ancestral_state_offset=ancestral_state_offset,
    )
    mutations = tables.mutations
    mutations.set_columns(
        site=mutations.site,
        node=mutations.node,
        time=mutations.time,
        parent=mutations.parent,
        derived_state=derived_state,
        derived_state_offset=derived_state_offset,
    )
    tables.sort()
    tables.build_index()
    expanded = {p: (int(new_position(p)), units[p]) for p in positions}
    return tables.tree_sequence(), expanded


def _from_tree_sequence_with_microsatellite_loci(ts, microsatellites):
    """
    As :func:`from_tree_sequence`, but also returns where the microsatellites are in each
    sample's genome (see :func:`_microsatellite_loci`), expanding the tree sequence once
    """
    expanded_ts, expanded = _expand_microsatellites(ts, microsatellites)
    gig = _from_alignment_tree_sequence(expanded_ts, expanded)
    return gig, _microsatellite_loci(expanded_ts, expanded)


def _microsatellite_loci(expanded_ts, expanded):
    """
    Where the microsatellites are in each sample's genome, given the result of
    :func:`_expand_microsatellites`, in the coordinates of the GIG it converts to (whose
    node IDs are the same), as arrays: ``(samples, unit_lengths, reference, offsets,
    num_units)``, where ``unit_lengths`` and ``reference`` (the reference coordinates) have
    one entry per microsatellite, in order along the genome, and ``offsets`` and
    ``num_units`` (32-bit integers) one row per sample (in the order of ``samples``) and one
    column per microsatellite. A sample's position is its reference coordinate plus its
    offset: less the number of its gaps before it (including those of other indels). As in the conversion,
    an isolated sample with no mutation has an unknown state (no gaps and no repeats).
    """
    unit_lengths = {coordinate: len(motif) for coordinate, motif in expanded.values()}
    coordinates = sorted(unit_lengths)
    column = {coordinate: i for i, coordinate in enumerate(coordinates)}
    samples = expanded_ts.samples()
    gaps = np.zeros(len(samples), dtype=np.int64)  # each sample's gaps so far
    offsets = np.zeros((len(samples), len(coordinates)), dtype=np.int32)
    num_units = np.zeros((len(samples), len(coordinates)), dtype=np.int32)
    sites = _Sites(expanded_ts)
    variant = tskit.Variant(expanded_ts, samples=samples)
    for site, coordinate in enumerate(sites.position):
        if coordinate not in column and not any(GAP in allele for allele in sites.alleles(site)):
            continue  # no gaps, so no change in the samples' positions
        variant.decode(site)
        # A missing genotype (-1, an isolated sample) is the last allele, None
        allele_gaps = np.array([0 if allele is None else allele.count(GAP) for allele in variant.alleles])
        if coordinate in column:
            unit = unit_lengths[coordinate]
            allele_units = np.array(
                [0 if allele is None else (len(allele) - allele.count(GAP)) // unit for allele in variant.alleles]
            )
            offsets[:, column[coordinate]] = _as_int32(-gaps)
            num_units[:, column[coordinate]] = _as_int32(allele_units[variant.genotypes])
        gaps += allele_gaps[variant.genotypes]
    units = np.array([unit_lengths[c] for c in coordinates], dtype=np.int64)
    return samples, units, np.array(coordinates, dtype=np.int64), offsets, num_units


def _as_int32(values):
    """``values`` as 32-bit integers, checking that they fit"""
    values = np.asarray(values)
    limits = np.iinfo(np.int32)
    if len(values) > 0 and (values.min() < limits.min or values.max() > limits.max):
        raise ValueError("Microsatellite loci must have offsets and numbers of units that fit in 32 bits")
    return values.astype(np.int32)
