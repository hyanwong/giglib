"""
The base class for simple forward-time (discrete-time Wright-Fisher) simulators that record
their genealogies as GIGs. The simulators are based on the forward-time simulation tutorial
for tskit (https://tskit.dev/tutorials/forward_sims.html).
"""

import inspect
import json
import math

import numpy as np

import giglib as gigl
from giglib import provenance


class DTWF_simulator:
    """
    A simple base simulator class, mostly code from
    https://tskit.dev/tutorials/forward_sims.html
    """

    # For visualising unsimplified tree sequences, it helps to flag all nodes as samples
    default_node_flags = gigl.NODE_IS_SAMPLE
    # Whether to pass each parent's two genomes to plan_inheritance in a random order,
    # rather than maternal first: needed if a simulator's rules for placing a crossover
    # aren't symmetrical in the two genomes (see DTWF_microsatellite_sim.find_crossover).
    # Off by default, so that other simulators' random numbers are drawn as before
    random_genome_order = False
    # The version of the provenance record of a run (see _record_run), which from_graph reads
    record_version = 1

    def __new__(cls, *args, **kwargs):
        # Keep the arguments of the constructor (with its defaults), whichever subclass it
        # is, as they will be recorded, for the provenance record of each run (see
        # _record_run): a copy, so that changing a list given to the constructor afterwards
        # doesn't change the record
        self = super().__new__(cls)
        arguments = inspect.signature(cls.__init__).bind_partial(self, *args, **kwargs)
        arguments.apply_defaults()
        parameters = {name: value for name, value in arguments.arguments.items() if name != "self"}
        self._parameters = provenance.jsonable(parameters)
        # Those that JSON can't hold exactly, e.g. a function (recorded by name), which from_graph can't restore
        self._not_restorable = [name for name, value in parameters.items() if not _restorable(value)]
        return self

    def make_diploids(self, time, parent_individuals, node_flags=None):
        """
        Make a set of individuals with their diploid genomes by adding to tables,
        returning two arrays of IDs: the individual IDs and the node IDs.
        """
        individual_ids = [self.tables.individuals.add_row(parents=p) for p in parent_individuals]
        if node_flags is None:
            node_flags = self.default_node_flags
        individual = np.broadcast_to(individual_ids, (2, len(individual_ids))).T

        node_ids = []
        for data in zip(*np.broadcast_arrays(time, node_flags, individual)):
            node_ids.append(
                [self.tables.nodes.add_row(tm, flags=flags, individual=ind_id) for tm, flags, ind_id in zip(*data)]
            )
        return individual_ids, node_ids

    def new_population(self, time, size=None, recombination_rate=0, node_flags=None):
        """
        If num_diploids is specified, use this as the number of diploids in the new
        population, otherwise use the number of diploids in the previous population.
        """
        if self.pop is None:
            raise ValueError("Need to initialise a new population first")
        self.validate()  # the iedges of the parents, added in earlier generations
        prev_pop = self.pop

        # Cache the list of individual IDs in the previous population, for efficiency
        prev_individuals = np.array([i for i in prev_pop.keys()], dtype=np.int32)

        if size is None:
            size = len(prev_pop)

        # 1. Pick individual parent ID pairs at random, `replace=True` allows selfing, each
        # parent chosen independently with probability proportional to its weight (its
        # fitness) if the simulator gives weights, which is viability selection
        weights = self.parent_weights(prev_individuals)
        if weights is None:
            mum_dad_arr = self.rng.choice(prev_individuals, (size, 2), replace=True)
        else:
            weights = np.asarray(weights, dtype=float)
            if weights.shape != prev_individuals.shape or not np.all(np.isfinite(weights) & (weights >= 0)):
                raise ValueError("Parent weights must be one per individual, finite and none negative")
            if not weights.max() > 0:
                raise ValueError("Parent weights must not all be zero")
            weights = weights / weights.max()  # (so that very large weights can't overflow their sum)
            mum_dad_arr = self.rng.choice(prev_individuals, (size, 2), replace=True, p=weights / weights.sum())
        # With random_genome_order, swap the order of each parent's two genomes at random,
        # drawn for every genome of the generation at once, so that plan_inheritance can
        # use the order it is given
        if self.random_genome_order:
            swap_arr = self.rng.random((size, 2)) < 0.5
        else:
            swap_arr = np.zeros((size, 2), dtype=bool)
        # 2. Get new individual IDs + twice as many new node IDs
        child_id_arr, child_genomes_arr = self.make_diploids(time, mum_dad_arr, node_flags)
        assert len(mum_dad_arr) == len(child_id_arr) == len(child_genomes_arr)
        self.pop = dict(zip(child_id_arr, child_genomes_arr))  # individual ID: its genome IDs
        self.prepare_generation()
        # 3. Plan how each child genome inherits from its parent's genomes. This only reads the
        # parents' ancestry, and changes neither the tables nor anything else shared, so that
        # the children's plans don't depend on each other (and could be made in parallel)
        plans = []
        for mother_and_father, swaps, child_genomes in zip(mum_dad_arr, swap_arr, child_genomes_arr):
            for child_genome, parent_individual, swap in zip(child_genomes, mother_and_father, swaps):
                parent_genomes = prev_pop[parent_individual]
                if swap:
                    parent_genomes = parent_genomes[::-1]
                plans.append((child_genome, self.plan_inheritance(parent_genomes, recombination_rate, self.rng)))
        # 4. Add the children's inheritance to the tables, and validate it
        for child_genome, plan in plans:
            self.add_inheritance(child_genome, plan)
        self.validate()

    def parent_weights(self, individuals):
        """
        The relative chances of each of ``individuals`` (those of the current generation)
        being chosen as each parent of each child of the next generation, e.g. their
        fitnesses, worked out once per generation before any child is planned; or None (the
        default) for equal chances
        """
        return None

    def prepare_generation(self):
        """
        Called once a generation's genomes are added to the tables, before any of them are
        planned (see :meth:`plan_inheritance`): a subclass can update here anything that the
        plans read, so that making a plan changes nothing shared
        """

    def plan_inheritance(self, parent_nodes, recombination_rate, rng):
        """
        Plan how a child genome inherits from the two genomes of one of its parents
        (``parent_nodes``), drawing any random numbers from ``rng``: return a plan for
        ``add_inheritance()``, by default a list of the iedges to add, each as a dict of
        the arguments to :meth:`~giglib.tables.IEdgeTable.add_row` other than the child
        (including ``parent``).
        This must only read the tables (and other state of the simulator), not change them,
        so that the plans of a generation's children don't depend on each other.
        """
        # For the first generation, this will need to use self.seq_lens
        # to establish the number of chromosomes and their correct bounds
        raise NotImplementedError("Implement a plan_inheritance method to make a DTWF simulator")

    def add_inheritance(self, child, plan):
        """
        Add the inheritance of genome ``child``, as planned by :meth:`plan_inheritance`, to
        the tables
        """
        for iedge in plan:
            self.add_iedge_row(child, **iedge)

    def initialise_population(
        # seq_lens is a dict mapping chromosome number to sequence length
        self,
        time,
        size,
        seq_lens,
        node_flags=None,
    ) -> dict[int, tuple[int, int]]:
        self.tables.clear()
        self.pop = None
        # In order of chromosome, so that each genome's iedges are added in order (as validated)
        self.seq_lens = dict(sorted(seq_lens.items()))
        return dict(
            zip(
                *self.make_diploids(
                    time,
                    parent_individuals=np.array([], dtype=int).reshape(size, 0),
                    node_flags=node_flags,
                )
            )
        )

    def __init__(self, skip_validate=False, initial_sizes=None, *, simplify_interval=None, full_simplify_interval=None):
        """
        Create a simulation class, which can then simulate a forward Discrete Time
        Wright-Fisher model with varying population sizes over generations.

        By default, the whole genealogy is kept. With ``simplify_interval``, the tables
        are simplified with respect to the current population every this many
        generations, with a horizon at the founders' time (*restricted simplification*, see
        :meth:`simplify`), so that the founders' history (e.g. generated by msprime) isn't traced
        again each time; every 10 to 20 generations is a reasonable start. With
        ``full_simplify_interval``, they are also simplified fully (without a horizon)
        every this many generations, which removes what is no longer needed of the
        founders' history, but costs more, so is best done rarely (see
        :ref:`sec_tools_simulation_realistic_start`). If either is given, they are simplified fully at
        the end of each run, so the result only has the ancestry of the last generation.

        If skip_validate is False (default), the iedges are validated at the start of
        each generation, so that find_homology() can be used on the parents (it only
        needs the parents' iedges, added in earlier generations, to be validated), and
        again once the children's iedges are added, so that every row is validated
        whenever a lineage is traced (which then needn't check each node's rows).
        Setting this to True instead marks them as valid without checking, which saves
        a little simulation time, at the expense of not doing any validation (dangerous!)

        If initial_sizes is specified, it should be an array of the expected sizes
        for each table, see the ``gigl.Tables.__init__`` method for more information.
        """
        self.tables = gigl.Tables(initial_sizes=initial_sizes)
        self.tables.time_units = "generations"  # optional, but helpful when plotting
        self.skip_validate = skip_validate
        for interval in (simplify_interval, full_simplify_interval):
            if interval is not None and interval < 1:
                raise ValueError("Simplification intervals must be at least 1")
        self.simplify_interval = simplify_interval
        self.full_simplify_interval = full_simplify_interval
        self.horizon = None  # the founders' time (which increases if times are shifted)
        self._generations_done = 0  # since the founders, for the simplification schedule

    def simplify(self, horizon=None):
        """
        Simplify the tables with respect to the current population (see
        :meth:`giglib.Tables.simplify`), with the given ``horizon`` (e.g. the founders'
        time, which the simulation keeps as ``self.horizon``): nodes at least that old are
        kept unchanged. The node IDs
        that the simulation holds (e.g. of the current population) are updated.
        """
        current = [u for nodes in self.pop.values() for u in nodes]
        self.tables.sort()
        self.validate()
        node_map = self.tables.simplify(current, horizon=horizon, record_provenance=False)
        self.pop = {individual: tuple(int(node_map[u]) for u in nodes) for individual, nodes in self.pop.items()}
        self._remap_nodes(node_map, current)

    def _remap_nodes(self, node_map, current):
        """
        Update any node IDs that a subclass holds, after simplifying, given the map from
        old to new node IDs, and the (old) IDs of the current population's genomes
        """
        pass

    def _run_generations(self, gens, sizes, node_flags=None):
        """
        Add ``gens`` generations, at times ``gens - 1`` down to 0, the one at time ``t``
        with ``sizes[-t - 1]`` diploids, simplifying as scheduled (see ``__init__``)
        """
        simplifying = self.simplify_interval is not None or self.full_simplify_interval is not None
        while gens > 0:
            gens -= 1
            self.new_population(gens, size=sizes[-gens - 1], node_flags=node_flags)
            self._generations_done += 1
            if self.full_simplify_interval is not None and self._generations_done % self.full_simplify_interval == 0:
                self.simplify()
            elif self.simplify_interval is not None and self._generations_done % self.simplify_interval == 0:
                self.simplify(horizon=self.horizon)
        if simplifying:
            self.simplify()

    def _seed(self, random_seed):
        """
        Make the random number generator for a run, from ``random_seed``, or if that is
        None, from a seed drawn at random: return the seed, for the run's provenance record
        """
        if random_seed is None:
            random_seed = int(np.random.default_rng().integers(1, 2**32))
        self.rng = np.random.default_rng(random_seed)
        return random_seed

    def _record_run(self, command, **arguments):
        """
        Add a provenance record of a run (e.g. ``command="run"``), with the simulator's class
        and the arguments of its constructor, and the arguments of the run (which should
        include its random seed), so that the run can be repeated
        """
        simulator = {
            "class": self._class_name(),
            "record_version": self.record_version,
            "parameters": self._parameters,
            "not_restorable": self._not_restorable,
        }
        parameters = {"command": command, "simulator": simulator, **arguments}
        self.tables.provenances.add_row(provenance.make_record(parameters))

    @classmethod
    def _class_name(cls):
        return f"{cls.__module__}.{cls.__qualname__}"

    @classmethod
    def from_graph(cls, gig, **parameters):
        """
        Make a simulator of this class with the parameters of the latest run of one recorded
        in the GIG's provenance (see :ref:`sec_usage_provenance`), e.g. to continue a saved
        simulation with ``run_from_graph()``. Parameters given here replace those recorded.
        Any that the record can't hold exactly (e.g. a fitness function, recorded by name) must
        be given. Tuples are recorded as lists, which the simulators accept in their place.

        :param giglib.Graph gig: A GIG made by a simulator of this class
        :param parameters: Any parameters of the constructor, to replace those recorded
        :return: A simulator
        :raises ValueError: If the GIG has no record of a run of a simulator of this class,
            or the record is of another version, or a parameter that it can't hold isn't given
        """
        name = cls._class_name()
        simulator = None
        for row in reversed(gig.provenances):
            try:
                record = json.loads(row.record)
            except ValueError:  # (records aren't checked, so may not be JSON)
                continue
            recorded = record.get("parameters") if isinstance(record, dict) else None
            if isinstance(recorded, dict) and isinstance(recorded.get("simulator"), dict):
                if recorded["simulator"].get("class") == name:
                    simulator = recorded["simulator"]
                    break
        if simulator is None:
            raise ValueError(f"The GIG has no provenance record of a run of {name}")
        if simulator.get("record_version") != cls.record_version:
            raise ValueError(
                f"The GIG's record of {name} is of version {simulator.get('record_version')!r}, not "
                f"{cls.record_version}, so its parameters can't be read"
            )
        missing = [p for p in simulator["not_restorable"] if p not in parameters]
        if missing:
            raise ValueError(f"These parameters can't be read from the record, so must be given: {missing}")
        return cls(**{**simulator["parameters"], **parameters})

    def add_iedge_row(self, child, parent, **kwargs):
        self.tables.iedges.add_row(child, parent, **kwargs)

    def validate(self):
        """
        Validate the iedges added since the last call (e.g. those of the last child
        genome), or if ``skip_validate`` is True, mark them as valid without checking
        """
        if self.skip_validate:
            self.tables.iedges.set_bitflag(gigl.ValidityFlags.IEDGES_ALL)
        else:
            self.tables.validate(gigl.ValidityFlags.IEDGES_ALL)

    def output_graph(self):
        """
        The simulated GIG, in which only the last generation (at time 0) is flagged as
        samples. Node IDs are those of the simulation's tables (which, in simulators that
        have one, include the founders' common ancestor, at time +inf, through which the
        founders are homologous, as during the simulation).
        """
        tables = self.tables.copy()
        nodes = tables.nodes
        for u, node in enumerate(nodes):
            if node.time == 0:
                nodes[u] = node._replace(flags=node.flags | gigl.NODE_IS_SAMPLE)
            else:
                nodes[u] = node._replace(flags=node.flags & ~gigl.NODE_IS_SAMPLE)
        return tables.graph()

    def run(
        self,
        num_diploids,
        seq_lens,
        gens,
        *,
        num_chromosomes=1,
        random_seed=None,
        initial_node_flags=None,
        further_node_flags=None,
    ):
        """
        Initialise and run a new population for a given number of generations. The last
        generation will be at time 0 and the first at time `gens`.

        The num_diploids param can be an array of length `gens + 1` giving the diploid
        population size in each generation. This allows quick growth of a population.

        ``initial_node_flags`` will be passed as node_flags to the
        ``initialise_population()`` method. ``further_node_flags`` will be passed
        to subsequent generations.

        Returns a GIG of the ancestry of the population at time 0 (see :meth:`output_graph`)
        """
        arguments = {
            "num_diploids": num_diploids,
            "seq_lens": seq_lens,
            "gens": gens,
            "num_chromosomes": num_chromosomes,
            "random_seed": self._seed(random_seed),
            "initial_node_flags": initial_node_flags,
            "further_node_flags": further_node_flags,
        }
        try:
            seq_lens = {chrom: length for chrom, length in seq_lens.items()}
        except AttributeError:
            seq_lens = {chrom: length for chrom, length in enumerate(seq_lens)}
        if isinstance(num_diploids, int):
            num_diploids = [num_diploids] * (gens + 1)

        self.pop = self.initialise_population(
            gens,
            num_diploids[-gens - 1],
            node_flags=initial_node_flags,
            seq_lens=seq_lens,
        )
        self.horizon, self._generations_done = gens, 0
        self._run_generations(gens, num_diploids, node_flags=further_node_flags)
        self.tables.sort()
        self._record_run("run", **arguments)
        return self.output_graph()

    def run_more(self, num_diploids, gens, random_seed=None):
        """
        The num_diploids parameter can be an array of length `gens` giving the diploid
        population size in each generation.
        """
        if self.pop is None:
            raise ValueError("Need to call run() first")
        # Without a seed, the run continues with the generator's current state, so that is recorded
        arguments = {"num_diploids": num_diploids, "gens": gens, "random_seed": random_seed, "rng_state": None}
        if random_seed is None:
            arguments["rng_state"] = self.rng.bit_generator.state
        else:
            self.rng = np.random.default_rng(random_seed)
        if isinstance(num_diploids, int):
            num_diploids = [num_diploids] * (gens)

        # augment the generations
        self.tables.change_times(gens)
        self.horizon += gens
        self._run_generations(gens, num_diploids)
        self.tables.sort()
        self._record_run("run_more", **arguments)
        return self.output_graph()


def _restorable(value):
    """
    Whether ``value`` is recorded in JSON as a value that gives the same result when given
    back (tuples become lists, numpy numbers Python numbers, and dict keys must be strings, or
    integers, which are recorded as strings, so a constructor that takes a dict with integer
    keys must accept them as strings too, as ``DTWF_microsatellite_sim`` does for ``loci``;
    infinite and NaN numbers are recorded as strings, so can't be, nor can a numpy number
    with no Python equivalent, e.g. a ``longdouble``), as by :func:`giglib.provenance.jsonable`
    """
    if isinstance(value, np.generic):
        value = value.tolist()  # (as jsonable does: a longdouble stays one, so isn't restorable)
    if isinstance(value, float):
        return math.isfinite(value)
    if value is None or isinstance(value, bool | int | str):
        return True
    if isinstance(value, list | tuple):
        return all(_restorable(item) for item in value)
    if isinstance(value, dict):
        keys_ok = all(isinstance(key, str | int | np.integer) and not isinstance(key, bool) for key in value)
        return keys_ok and all(_restorable(item) for item in value.values())
    return False
