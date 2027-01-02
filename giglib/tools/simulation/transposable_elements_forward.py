"""
Two forward-time simulators of a family of transposable elements (TEs), whose copies can copy
themselves to new places in the genome (copy-and-paste transposition), with different rules
for which copies can still do so (see :ref:`sec_design_simulators_tes`). The functions that
work out the copies from a GIG alone, by the same rules, and the pieces of an element that the
simulators work with, are in :mod:`~giglib.tools.simulation.transposable_elements`.
"""

import bisect
import math

import numpy as np

from ...tables import MUTATION_IS_MARK
from .crossovers import DTWF_crossover_sim, copy_segments, segment_iedges, split_segments
from .transposable_elements import (
    POOL,
    TE_MARK,
    activity_site,
    competent_copies,
    copies_from_pieces,
    element_pieces,
    merge_pieces,
    recorded_element,
    remove_positions,
    unmarked_copies,
)

_MARK_FLAGS = MUTATION_IS_MARK | TE_MARK


class _DTWF_TE_base(DTWF_crossover_sim):
    """
    What the two simulators share: one crossover per meiosis, founders whose copies inherit
    from the family's node of origin, transposition, the pool of unlinked copies, and a cache
    of something about each genome of the current generation (its pieces of the element, or
    its competent copies, on the focal chromosome), made by :meth:`plan_inheritance` in a
    subclass.

    A copy's *activity site* is the position of its first base (position 0 of the element):
    the left end of a forwards copy, and the right end of a reversed one.

    The copies in the pool (chromosome :data:`~.POOL`) are each whole, forwards and competent:
    a copy there that dies (is mutated or silenced) is dropped, as nothing recombines there
    to bring it back. So the cache of the pool is just the number of copies in it, and the
    rules of the two simulators are the same there.
    """

    def __init__(
        self,
        element_length,
        copies,
        *,
        transposition_rate,
        mutation_rate,
        min_chain_length,
        max_gap,
        silencing_rate=0,
        excision_rate=0,
        fitness=None,
        pool_copies=0,
        focal_share=1,
        family="TE",
        sample_crossovers=True,
        require_crossover=False,
        skip_validate=False,
        initial_sizes=None,
        simplify_interval=None,
        full_simplify_interval=None,
    ):
        super().__init__(
            min_chain_length=min_chain_length,
            max_gap=max_gap,
            sample_crossovers=sample_crossovers,
            require_crossover=require_crossover,
            skip_validate=skip_validate,
            initial_sizes=initial_sizes,
            simplify_interval=simplify_interval,
            full_simplify_interval=full_simplify_interval,
        )
        if element_length < 1:
            raise ValueError("element_length must be at least 1")
        self.element_length = element_length
        self._founder_copies = sorted(copies)
        if not (isinstance(pool_copies, int) and pool_copies >= 0):
            raise ValueError("pool_copies must be a whole number, not negative")
        if not self._founder_copies and pool_copies == 0:
            # (with none, nothing can happen, and simplification removes the node of origin)
            raise ValueError("The founders need at least one copy")
        for start, next_start in zip(self._founder_copies, self._founder_copies[1:]):
            if start + element_length > next_start:
                raise ValueError("Copies must not overlap")
        if self._founder_copies and self._founder_copies[0] < 0:
            raise ValueError("Copies must be within the sequence")
        for name, rate in [
            ("transposition_rate", transposition_rate),
            ("silencing_rate", silencing_rate),
            ("excision_rate", excision_rate),
            ("focal_share", focal_share),
        ]:
            if not 0 <= rate <= 1:  # (also rejects NaN)
                raise ValueError(f"{name} must be a probability, between 0 and 1")
        if not 0 <= mutation_rate < math.inf:  # (a rate per position, which can exceed 1; also rejects NaN)
            raise ValueError("mutation_rate must be finite and not negative")
        self.transposition_rate = transposition_rate
        self.mutation_rate = mutation_rate
        self.silencing_rate = silencing_rate
        self.excision_rate = excision_rate
        self.fitness = fitness
        self.pool_copies = pool_copies
        self.focal_share = focal_share
        self.family = family
        self.origin_node = None
        self._cache = {}  # for each current genome, what the subclass keeps about it
        self._pool = {}  # for each current genome, the number of copies in its pool

    def _founder_cache(self):
        """
        What the cache holds for each founder, all of whose copies are whole and competent
        """
        raise NotImplementedError

    def _rebuild_cache(self, gig, nodes):
        """
        What the cache holds for each of ``nodes``, worked out from the GIG alone (see
        :meth:`run_from_graph`)
        """
        raise NotImplementedError

    def run_from_graph(self, gig, gens, *, num_diploids=None, random_seed=None):
        """
        Continue a population given as a GIG forward in time, for ``gens`` generations, e.g.
        the output of an earlier simulation, saved and loaded (a simulator with the same
        parameters can be made from its provenance record with :meth:`from_graph`). The
        founders are the sample nodes at time 0 (e.g. the last generation of the earlier
        simulation), which must be in pairs that are the two genomes of an individual, with
        only the focal chromosome (0) and the pool (:data:`~.POOL`). Their copies, and the
        numbers of copies in their pools, are worked out from the GIG alone, from the element
        recorded by the family's node of origin, so ``copies`` and ``pool_copies`` given to the
        constructor are ignored, but the element must have the same length. If every copy has
        been lost, and simplifying fully has removed the node of origin, the founders have
        none.

        :param giglib.Graph gig: The population to start from
        :param int gens: The number of generations to simulate
        :param int num_diploids: The number of diploids in each generation (default: the
            number of founders)
        :param int random_seed: The random seed (default: None, for a seed drawn at random,
            which is recorded)
        :return: A GIG, of the founders' ancestry and the simulated generations
        :rtype: giglib.Graph
        """
        element = recorded_element(gig, self.family)
        if element is not None and element.right - element.left != self.element_length:
            raise ValueError(
                f"The GIG's element is {element.right - element.left} long, not element_length ({self.element_length})"
            )
        founders = self._sample_founders(gig)
        random_seed = self._start_from_graph(gig, founders, random_seed, chromosomes=(0, POOL))
        self.origin_node = None if element is None else element.node
        self._cache = self._rebuild_cache(gig, founders)
        # (every copy in a pool is whole and competent, one after another, as dead ones are dropped)
        pools = competent_copies(gig, founders, family=self.family, chromosome=POOL)
        self._pool = {u: len(pools[u]) for u in founders}
        for u in founders:
            if pools[u] != [(k * self.element_length, False) for k in range(len(pools[u]))]:
                raise ValueError(f"The pool of genome {u} isn't made of whole, competent copies, one after another")
        if num_diploids is None:
            num_diploids = len(self.pop)
        self._continue(num_diploids, gens)
        arguments = {"founders": founders, "gens": gens, "num_diploids": num_diploids, "random_seed": random_seed}
        self._record_run("run_from_graph", **arguments)
        return self.output_graph()

    def initialise_population(self, time, size, seq_lens, node_flags=None):
        if set(seq_lens) != {0}:
            # (Several chromosomes, with copies moving between them, are still to do: #469)
            raise ValueError("This simulator only supports a single chromosome (0), with the pool for the rest")
        self.origin_node = None  # (made when the first founder's iedges are added)
        pop = super().initialise_population(time, size, seq_lens, node_flags)
        if self._founder_copies and self._founder_copies[-1] + self.element_length > seq_lens[0]:
            raise ValueError("Copies must be within the sequence")
        self._cache = {u: self._founder_cache() for nodes in pop.values() for u in nodes}
        self._pool = {u: self.pool_copies for nodes in pop.values() for u in nodes}
        self.validate()  # the founders' iedges (so that e.g. genome_lengths works after 0 generations)
        return pop

    def add_founder_iedges(self, u, chromosome, length):
        """
        The founders all inherit their whole genome from one *founder genome* (a node one
        unit of time above them), which inherits the copies from the node of origin, and
        the rest from the default homology root. So the founders' copies are homologous
        through the node of origin, and each founder has one iedge, however many copies
        there are (rather than one for each copy and each stretch between them, which
        simplification would then have to work through for every founder), and one more
        for its pool, if it has copies there
        """
        if self.origin_node is None:
            # The tables have just been cleared, and the default homology root made
            element = {"left": 0, "right": self.element_length, "family": self.family}
            self.origin_node = self.tables.nodes.add_row(time=np.inf, metadata={"transposable_elements": [element]})
            self._founder_genome = self.tables.nodes.add_row(time=self.tables.nodes[u].time + 1)
            pieces = []  # (parent, child_left, child_right, parent_left)
            left = 0
            for start in self._founder_copies:
                pieces.append((self.default_homology_root, left, start, left))
                pieces.append((self.origin_node, start, start + self.element_length, 0))
                left = start + self.element_length
            pieces.append((self.default_homology_root, left, length, left))
            for parent, child_left, child_right, parent_left in pieces:
                if child_right > child_left:
                    self._add_iedge(
                        self._founder_genome,
                        parent,
                        child_left=child_left,
                        child_right=child_right,
                        parent_left=parent_left,
                        chromosome=chromosome,
                    )
            for k in range(self.pool_copies):  # (after chromosome 0, as the iedges must be in order)
                self.add_iedge_row(
                    self._founder_genome,
                    self.origin_node,
                    child_left=k * self.element_length,
                    child_right=(k + 1) * self.element_length,
                    parent_left=0,
                    parent_right=self.element_length,
                    child_chromosome=POOL,
                    parent_chromosome=chromosome,
                )
        self._add_iedge(u, self._founder_genome, child_left=0, child_right=length, parent_left=0, chromosome=chromosome)
        if self.pool_copies > 0:
            pool_length = self.pool_copies * self.element_length
            self._add_iedge(
                u, self._founder_genome, child_left=0, child_right=pool_length, parent_left=0, chromosome=POOL
            )

    def _add_iedge(self, child, parent, *, child_left, child_right, parent_left, chromosome):
        """
        Add an iedge between the same chromosome of ``child`` and ``parent``, in the same
        orientation
        """
        self.add_iedge_row(
            child,
            parent,
            child_left=child_left,
            child_right=child_right,
            parent_left=parent_left,
            parent_right=parent_left + child_right - child_left,
            child_chromosome=chromosome,
            parent_chromosome=chromosome,
        )

    def new_population(self, time, size=None, recombination_rate=0, node_flags=None):
        super().new_population(time, size, recombination_rate, node_flags)
        # Keep only the cache of the new generation: the parents' is no longer needed
        self._cache = {u: self._cache[u] for nodes in self.pop.values() for u in nodes}
        self._pool = {u: self._pool[u] for nodes in self.pop.values() for u in nodes}

    def _remap_nodes(self, node_map, current):
        super()._remap_nodes(node_map, current)
        # Once every copy is lost, simplifying fully removes the node of origin
        origin = int(node_map[self.origin_node]) if self.origin_node is not None else -1
        self.origin_node = None if origin == -1 else origin
        self._cache = {int(node_map[u]): self._cache[u] for u in current}
        self._pool = {int(node_map[u]): self._pool[u] for u in current}

    @property
    def pool(self):
        """
        The number of copies in the pool of each genome of the current generation (each
        whole and competent, one after another from position 0 of chromosome :data:`~.POOL`),
        as a dict mapping each genome to its number
        """
        return dict(self._pool)

    @property
    def genome_lengths(self):
        """
        The length of each genome of the current generation (its focal chromosome and its
        pool), as a dict mapping each genome to its length. With one family of elements and no
        other changes in length, a genome's length is the founders' length plus the element's
        length for each copy gained (dead or alive, with partial pieces counting in proportion
        to their length, but leaving out the dead copies dropped from the pool), so it can
        stand in for the total number of copies, which the simulator doesn't keep. (This is
        exact if ``max_gap`` is 0: otherwise a crossover can bridge a small gap, duplicating
        or deleting a few positions)
        """
        lengths = self.tables.iedges.max_pos_as_child  # (the founders inherit from the founder genome)
        return {
            u: (lengths(u, chromosome=0) or 0) + self._pool[u] * self.element_length
            for nodes in self.pop.values()
            for u in nodes
        }

    def parent_weights(self, individuals):
        """
        The fitness of each individual, from its number of competent copies (including those
        in its pool) and its genome length (each summed over its two genomes), if a
        ``fitness`` function is given:
        viability selection, as in the classic theory (see :ref:`sec_design_simulators_tes`)
        """
        if self.fitness is None:
            return None
        copies = self.copies
        lengths = self.genome_lengths
        return [
            self.fitness(sum(len(copies[u]) + self._pool[u] for u in self.pop[i]), sum(lengths[u] for u in self.pop[i]))
            for i in individuals
        ]

    def _pool_copies(self, parent_nodes, rng):
        """
        The copies that a child inherits in its pool, each as a list of segments: each copy
        in the pool of each of ``parent_nodes`` (the parent's two genomes) is passed on with
        probability 1/2, independently, those of the first genome first
        """
        length = self.element_length
        return [
            [[parent, int(k) * length, length, False, POOL]]
            for parent in parent_nodes
            for k in np.flatnonzero(rng.random(self._pool[parent]) < 0.5)
        ]

    def _pool_pieces(self, parent):
        """
        The pieces of the element (see :func:`~.whole_copies`) in the pool of ``parent``: whole
        forwards copies, one after another
        """
        return _pieces_of_copies(
            [(k * self.element_length, False) for k in range(self._pool[parent])], self.element_length
        )

    def _transpose(self, segments, copies, pool, rng):
        """
        Each of the competent ``copies`` of a genome's focal chromosome made of ``segments``,
        and each copy of its ``pool`` (a list of copies, each a list of segments), makes a new
        copy of itself (as segments of the parents) with probability ``transposition_rate``,
        and is excised (left out of the child's genome) with probability ``excision_rate``.
        Each new copy lands on the focal chromosome with probability ``focal_share``, where
        it is inserted at a random place in a random orientation (one after another), and
        otherwise is added to the end of the pool, forwards (changing ``segments`` and
        ``pool`` in place). So each copy changes the expected number of copies by
        ``transposition_rate - excision_rate``, whether or not it is excised
        """
        length = self.element_length
        sources = [(segments, start, is_reversed) for start, is_reversed in copies]
        sources += [(copy, 0, False) for copy in pool]
        to_focal, to_pool = [], []
        for source, start, is_reversed in sources:
            if rng.random() < self.transposition_rate:
                # (no random number is drawn for where it lands if every new copy is focal)
                if self.focal_share == 1 or rng.random() < self.focal_share:
                    to_focal.append(copy_segments(source, start, start + length, reverse=rng.random() < 0.5))
                else:
                    to_pool.append(copy_segments(source, start, start + length, reverse=is_reversed))
        if self.excision_rate > 0:
            excised = [start for start, _ in copies if rng.random() < self.excision_rate]
            for start in reversed(excised):  # from the right, so the starts of the others don't move
                i = split_segments(segments, start)
                j = split_segments(segments, start + length)
                del segments[i:j]
            pool[:] = [copy for copy in pool if rng.random() >= self.excision_rate]
        for new_copy in to_focal:
            genome_length = sum(segment[2] for segment in segments)
            i = split_segments(segments, int(rng.integers(genome_length + 1)))
            segments[i:i] = new_copy
        pool += to_pool

    def _pool_survivors(self, pool, rng):
        """
        The copies of a child's ``pool`` that don't die, each being mutated with probability
        ``1 - exp(-mutation_rate * element_length)`` and otherwise silenced with probability
        ``silencing_rate``: a copy that dies is dropped, as it can't become competent again
        """
        survival = math.exp(-self.mutation_rate * self.element_length) * (1 - self.silencing_rate)
        return [copy for copy in pool if rng.random() < survival]

    def _pieces_by_source(self, parent_nodes, focal_pieces):
        """
        The pieces of the element (see :func:`~.whole_copies`) in each chromosome of each of
        ``parent_nodes``, for :func:`inherited_pieces`, given those of their focal
        chromosomes (a dict mapping each parent to its pieces)
        """
        by_source = {(parent, 0): focal_pieces[parent] for parent in parent_nodes}
        by_source.update({(parent, POOL): self._pool_pieces(parent) for parent in parent_nodes})
        return by_source

    def _pool_plan(self, pool):
        """
        The number of copies in a child's ``pool`` and the iedges of its pool
        """
        return len(pool), segment_iedges([segment for copy in pool for segment in copy], chromosome=POOL)

    def add_inheritance(self, child, plan):
        cache, pool, iedges, mutations = plan
        self._cache[child] = cache
        self._pool[child] = pool
        super().add_inheritance(child, iedges)
        # In order of position, as the mutations table requires, and a mutation before a
        # mark at the same position
        for position, derived_state, flags in sorted(mutations, key=lambda m: (m[0], m[2])):
            self.tables.mutations.add_row(child, position, derived_state, flags=flags)


class DTWF_TE_sim(_DTWF_TE_base):
    """
    A DTWF simulator with one crossover per meiosis (see
    :class:`~giglib.tools.simulation.crossovers.DTWF_crossover_sim`), and copies of one
    family of transposable elements, each ``element_length`` positions long, in which dead
    copies are *resurrectable*: a dead copy can be repaired by recombination.

    The family has a node of its own (its *node of origin*, ``origin_node``, at time +inf),
    whose genome is the family's element, and whose metadata records the element and its
    family as an anchored feature (see :ref:`sec_tools_annotations`). The founders all
    inherit their genomes from one *founder genome* (a node one unit of time above them),
    each of whose copies inherits the whole element from the node of origin, and the rest
    from the default homology root, so all copies are homologous through the node of
    origin.

    A copy is *competent* (able to transpose) if it is a whole copy of the element, in one
    orientation, and **none of its positions has a mutation on its path back to the node of
    origin**, nor its activity site (its first base) a mark of silencing. So a copy that is
    mutated, or broken by an insertion or by a crossover with part of another copy, can
    become whole and unmutated again through a later crossover ("repair by recombination"):
    the rule is about the history of each position, not of the copy as a whole. In each
    meiosis, after the crossover, in the chromosome that the child inherits (so after
    segregation: an assumption of the model, which keeps each new copy with its source, and
    so raises the variance of copy number; see :ref:`sec_design_simulators_te_theory`):

    - **Transposition:** each competent copy makes a new copy of itself with probability
      ``transposition_rate``, inserted at a random place in the child's genome (which can be
      inside another copy, breaking it), in a random orientation, or added to the pool (see
      ``focal_share``).
    - **Excision:** each competent copy is excised with probability ``excision_rate``, left
      out of the child's genome (a deletion, so nothing needs recording). A copy can both
      make a new copy and be excised in the same meiosis.
    - **Mutation:** each unmutated position of the element is hit with probability
      ``1 - exp(-mutation_rate)``, and the mutation is recorded in the GIG, with a random
      derived state. A mutation at a position that is mutated already would change nothing,
      so those aren't simulated.
    - **Silencing:** each competent copy is silenced with probability ``silencing_rate``
      (e.g. by the host), recorded as a mark (with flags :data:`~giglib.MUTATION_IS_MARK`
      and :data:`~.TE_MARK`) at its activity site. A copy's identity is its activity site,
      so a silenced copy can't be repaired: a copy made whole by recombination takes its
      activity site, and its fate, from one of the copies it is made from.

    As any piece of the element might become part of a competent copy later, the simulator
    keeps every unmutated *piece* of the element on the focal chromosome of each genome of
    the current generation (:attr:`pieces`), and works out the competent copies
    (:attr:`copies`) from them, and the number of copies in its pool (``sim.pool``). That is
    a cache of what the GIG gives: see :func:`~.element_pieces` and :func:`~.competent_copies`
    (with ``chromosome=POOL`` for the pool).

    :param int element_length: The length of the element
    :param list copies: The starts of the copies in the founders (on the focal chromosome,
        0, each forwards), which must not overlap: there must be at least one copy, here or
        in the pool
    :param float transposition_rate: The probability that a competent copy makes a new copy
        in each meiosis
    :param float mutation_rate: The rate of mutations per unmutated position per meiosis
    :param float silencing_rate: The probability that a competent copy is silenced in each
        meiosis (default 0)
    :param float excision_rate: The probability that a competent copy is excised in each
        meiosis (default 0): left out of the child's genome, with nothing left in its place
    :param fitness: An optional function ``fitness(copies, length)`` of the number of
        competent copies of an individual and of its genome length (each summed over its two
        genomes), giving its fitness: each parent is then chosen with probability
        proportional to its fitness (viability selection). The length stands in for the
        total number of copies, dead or alive, except the dead copies dropped from the pool
        (the length of each current genome is
        ``sim.genome_lengths``), e.g. for selection against all insertions, as in the classic
        theory. By default, all individuals have the same chance
    :param int pool_copies: The number of copies in the pool of each founder genome
        (default 0): unlinked copies, standing for those in the rest of the genome, each
        inherited independently, with probability 1/2 (see
        :ref:`sec_design_simulators_te_unlinked`). They are kept on chromosome :data:`~.POOL`,
        one after another, and a copy there that dies (is mutated or silenced) is dropped
    :param float focal_share: The probability that a new copy lands on the simulated (focal)
        chromosome, e.g. its share of the genome's length (default 1); otherwise it is added
        to the pool. With 0 and no founder copies on the focal chromosome, nothing is linked,
        as in the classic theory
    :param str family: The name of the family (default ``"TE"``)
    :param int min_chain_length: The shortest chain of homology in which a crossover can
        be placed (if longer than ``element_length``, crossovers can't join different copies)
    :param int max_gap: The largest gap between consecutive blocks of a chain
    :param bool sample_crossovers: As for the base class (default True)
    :param bool require_crossover: As for the base class (default False)
    :param int simplify_interval: If given, simplify the tables every this many
        generations, with a horizon at the founders (see
        :class:`~giglib.tools.simulation.dtwf.DTWF_simulator`), and fully at the end. The
        cache is kept, with its node IDs updated, as simplification makes no difference to
        it
    :param int full_simplify_interval: If given, simplify the tables fully every this
        many generations (and at the end)
    """

    @property
    def pieces(self):
        """
        The unmutated pieces of the element on the focal chromosome of each genome of the
        current generation (the pool's copies are counted by ``sim.pool``), as a dict
        mapping each genome to a list of ``(left, length, offset, sign)`` tuples in order
        along it (the cache: see :func:`~.whole_copies` for what the tuples mean, and
        :func:`~.element_pieces` for the same thing worked out from the GIG). A silenced
        activity site is left out, like a mutated position.
        """
        return {u: list(pieces) for u, pieces in self._cache.items()}

    @property
    def copies(self):
        """
        The competent copies on the focal chromosome of each genome of the current generation
        (the pool's copies are counted by ``sim.pool``), as a dict mapping
        each genome to a list of ``(start, reversed)`` tuples in order along it, worked out
        from :attr:`pieces` (see :func:`~.competent_copies`)
        """
        return {u: copies_from_pieces(pieces, self.element_length) for u, pieces in self._cache.items()}

    def _founder_cache(self):
        return [(start, self.element_length, 0, 1) for start in self._founder_copies]

    def _rebuild_cache(self, gig, nodes):
        return element_pieces(gig, nodes, family=self.family)

    def plan_inheritance(self, parent_nodes, _, rng):
        """
        Plan a child genome: its unmutated pieces of the element, the number of copies in
        its pool, its iedges (from a crossover between the two parent genomes, the copies
        its pool inherits, and any transpositions), and its mutations and marks
        """
        *_, segments = self.crossover_segments(parent_nodes, rng)
        pool = self._pool_copies(parent_nodes, rng)
        length = self.element_length
        by_source = self._pieces_by_source(parent_nodes, self._cache)
        self._transpose(segments, copies_from_pieces(inherited_pieces(segments, by_source), length), pool, rng)
        pool_size, pool_iedges = self._pool_plan(self._pool_survivors(pool, rng))
        # Mutation: each unmutated position of the element can be hit, and is then no part
        # of any competent copy, now or later
        pieces = inherited_pieces(segments, by_source)
        unmutated = sum(piece[1] for piece in pieces)
        num_mutations = rng.binomial(unmutated, 1 - math.exp(-self.mutation_rate))
        positions = sorted(_position_of(pieces, int(i)) for i in rng.choice(unmutated, num_mutations, replace=False))
        mutations = [(position, str(rng.choice(list("ACGT"))), 0) for position in positions]
        pieces = remove_positions(pieces, positions)
        # Silencing: a silenced activity site is left out of the pieces, as if mutated
        if self.silencing_rate > 0:
            sites = [
                activity_site(start, is_reversed, length)
                for start, is_reversed in copies_from_pieces(pieces, length)
                if rng.random() < self.silencing_rate
            ]
            mutations += [(site, "", _MARK_FLAGS) for site in sites]
            pieces = remove_positions(pieces, sorted(sites))
        return pieces, pool_size, segment_iedges(segments) + pool_iedges, mutations


class DTWF_TE_mark_sim(_DTWF_TE_base):
    """
    A faster alternative to :class:`DTWF_TE_sim`, with the same parameters, in which a copy
    that dies stays dead ("once dead, always dead": dead copies aren't resurrectable), and
    each death is recorded in the GIG as a mark at the copy's activity site (its first base).

    A copy is *competent* (able to transpose) if it is a whole copy of the element, in one
    orientation, every piece of which descends from a competent copy in a parent, and which
    isn't mutated or silenced. So a copy that is mutated, silenced, or broken by an
    insertion or by a crossover with part of a dead copy dies, and no piece of it makes a
    competent copy again, while a crossover between two competent copies at the same place
    leaves a competent copy. In each meiosis, after the crossover, in the chromosome that the
    child inherits (as for :class:`DTWF_TE_sim`):

    - **Death by breaking:** wherever the child inherits the activity site of a parent's
      competent copy, but the copy isn't whole any more, the activity site is marked, on
      the child (with flags :data:`~giglib.MUTATION_IS_MARK` and :data:`~.TE_MARK`).
    - **Transposition:** each competent copy makes a new copy of itself with probability
      ``transposition_rate``, and is excised with probability ``excision_rate``, as for
      :class:`DTWF_TE_sim`.
    - **Mutation:** each competent copy is mutated with probability ``1 - exp(-mutation_rate
      * element_length)``, at a random position in it, recorded in the GIG (with a random
      derived state), and its activity site is marked. Mutations elsewhere don't affect the
      ancestry, so aren't simulated.
    - **Silencing:** each competent copy that isn't mutated is silenced with probability
      ``silencing_rate``, and its activity site is marked.

    So a copy is competent exactly when its activity site has no mark on its path back to
    the node of origin. The simulator keeps only the competent copies on the focal chromosome
    of each genome of the current generation (:attr:`copies`), each a whole element, and the
    number of copies in its pool (``sim.pool``), as a cache of what the GIG gives (see
    :func:`~.unmarked_copies`, with ``chromosome=POOL`` for the pool).

    The parameters are as for :class:`DTWF_TE_sim`.
    """

    @property
    def copies(self):
        """
        The competent copies on the focal chromosome of each genome of the current generation
        (the pool's copies are counted by ``sim.pool``), as a dict mapping
        each genome to a list of ``(start, reversed)`` tuples in order along it (the cache:
        see :func:`~.unmarked_copies` for the same thing worked out from the GIG)
        """
        return {u: list(copies) for u, copies in self._cache.items()}

    def _founder_cache(self):
        return [(start, False) for start in self._founder_copies]

    def _rebuild_cache(self, gig, nodes):
        return unmarked_copies(gig, nodes, family=self.family)

    def plan_inheritance(self, parent_nodes, _, rng):
        """
        Plan a child genome: its competent copies, the number of copies in its pool, its
        iedges (from a crossover between the two parent genomes, the copies its pool
        inherits, and any transpositions), and its mutations and marks
        """
        *_, segments = self.crossover_segments(parent_nodes, rng)
        pool = self._pool_copies(parent_nodes, rng)
        length = self.element_length
        competent = {parent: _pieces_of_copies(self._cache[parent], length) for parent in parent_nodes}
        competent = self._pieces_by_source(parent_nodes, competent)
        self._transpose(segments, copies_from_pieces(inherited_pieces(segments, competent), length), pool, rng)
        pool_size, pool_iedges = self._pool_plan(self._pool_survivors(pool, rng))
        # The pieces of the parents' competent copies that the child inherits, and the
        # activity sites among them: those not of a whole copy any more are marked
        pieces = inherited_pieces(segments, competent)
        whole = copies_from_pieces(pieces, length)
        whole_sites = {activity_site(start, is_reversed, length) for start, is_reversed in whole}
        mutations = [(site, "", _MARK_FLAGS) for site in _activity_sites(pieces) if site not in whole_sites]
        copies = []
        p_mutation = 1 - math.exp(-self.mutation_rate * length)
        for start, is_reversed in whole:
            if rng.random() < p_mutation:
                position = start + int(rng.integers(length))
                mutations.append((position, str(rng.choice(list("ACGT"))), 0))
            elif not (self.silencing_rate > 0 and rng.random() < self.silencing_rate):
                copies.append((start, is_reversed))
                continue
            mutations.append((activity_site(start, is_reversed, length), "", _MARK_FLAGS))
        return copies, pool_size, segment_iedges(segments) + pool_iedges, mutations


def inherited_pieces(segments, pieces_by_source):
    """
    The pieces of the element (see :func:`~.whole_copies`) in a chromosome made of
    ``segments``: the parents' pieces in ``pieces_by_source`` (a dict mapping each
    ``(parent, chromosome)`` to the pieces on that chromosome of the parent), in the child's
    coordinates, in order along the child's chromosome
    """
    pieces = []
    lefts = {}  # the lefts of each source's pieces, which are in order and don't overlap
    child_start = 0
    for parent, parent_start, segment_length, segment_reversed, chromosome in segments:
        parent_end = parent_start + segment_length
        source = (parent, chromosome)
        parent_pieces = pieces_by_source[source]
        if source not in lefts:
            lefts[source] = [piece[0] for piece in parent_pieces]
        # Only the pieces that can overlap the segment: from the last that starts at or
        # before its start (found by bisection), to the last that starts before its end
        for i in range(max(bisect.bisect_right(lefts[source], parent_start) - 1, 0), len(parent_pieces)):
            piece_left, piece_length, offset, sign = parent_pieces[i]
            if piece_left >= parent_end:
                break
            lo, hi = max(parent_start, piece_left), min(parent_end, piece_left + piece_length)
            if lo >= hi:
                continue
            # The leftmost of the child's positions is the parent's position hi - 1 if
            # the segment is reversed, and lo otherwise
            if segment_reversed:
                left, from_position = child_start + parent_end - hi, hi - 1
            else:
                left, from_position = child_start + lo - parent_start, lo
            pieces.append(
                (left, hi - lo, offset + sign * (from_position - piece_left), -sign if segment_reversed else sign)
            )
        child_start += segment_length
    return merge_pieces(pieces)


def _pieces_of_copies(copies, element_length):
    """
    Whole copies, given as ``(start, reversed)``, as pieces (see :func:`~.whole_copies`)
    """
    return [
        (start, element_length, element_length - 1, -1) if is_reversed else (start, element_length, 0, 1)
        for start, is_reversed in copies
    ]


def _activity_sites(pieces):
    """
    The positions in the genome of position 0 of the element, in any of ``pieces``
    """
    sites = []
    for left, length, offset, sign in pieces:
        step = -offset * sign  # from the leftmost position to position 0 of the element
        if 0 <= step < length:
            sites.append(left + step)
    return sites


def _position_of(pieces, i):
    """
    The position in the genome of the ``i``th unmutated position of the element, counting
    along ``pieces`` in order
    """
    for left, length, _, _ in pieces:
        if i < length:
            return left + i
        i -= length
    raise ValueError(f"The pieces hold fewer than {i + 1} positions")
