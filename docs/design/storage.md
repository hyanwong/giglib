(sec_design_storage)=

# Internal storage

**Status: Implemented** (the "Current implementation" and "Public contract" sections describe
the code), **and Proposed** (the "Towards a bespoke core" section).
Related: {issue}`86` (speeding up forward simulations), {issue}`136` (immutable tables),
{issue}`138` (C and Rust APIs and core), {issue}`70` (iedge order), {issue}`71` (efficient
interval intersections).

## Summary

- Each table stores its fixed-width columns in a single preallocated numpy *structured array*,
  which grows by doubling. Variable-length ("ragged") columns, such as metadata, are stored in
  Python lists.
- Tables maintain *indexes* (e.g. the rows for each child) and *validity flags* as rows are
  added, so that algorithms can run directly on tables during a simulation, without first
  freezing them into a {class}`~giglib.Graph`.
- Columns are exposed as read-only numpy arrays. Rows are returned as named tuples created on
  access, and a {class}`~giglib.Graph` wraps a frozen set of tables, adding further indexes.
- This is a proof-of-concept implementation in Python. The likely endpoint is a bespoke core
  (probably in Rust). The public API, and the behaviour tests in the test suite, are intended
  to survive that change. The storage described here, and the tests in
  `tests/test_implementation.py`, are not.

## History

The storage has been rewritten several times, mainly for speed in forward simulations:

1. **Lists of objects** (September 2023). Each table was a Python list of row objects
   (initially dataclasses), with column arrays built on demand. This was simple, but slow:
   profiling forward simulations ({issue}`86`) showed much of the time going on creating and
   converting row objects.
2. **Validation on entry** (February 2024). Tables gained validity flags, checked as rows are
   added, and an index of the iedges for each child. This allowed algorithms such as
   `find_homology` to run directly on tables, rather than on a `Graph`, so simulations
   don't need to repeatedly freeze their tables. Tables can also be frozen, to make a `Graph`
   immutable. Iedges were also reordered to be grouped by child, in order of decreasing child
   time ({issue}`70`).
3. **numpy structured arrays** (March 2024). First for the iedges table, then for all tables.
   Rows are written into a preallocated array, which grows by doubling, so adding a row is
   cheap and columns are numpy arrays without copying. Initial sizes can be given when
   creating tables (e.g. when converting from _tskit_, where they are known), and chromosome
   columns use `int16` to save space. Sorting became in-place (April 2024).
4. **Mutations and read-only columns** (November 2026). A mutations table was added
   ({pr}`148`), with an index of the mutations for each node. Column accessors were then
   made to return read-only views ({pr}`151`, and {pr}`150` for mutations), so that indexes
   and validity flags cannot be silently invalidated by editing a column (see below).

## Current implementation

### Fixed-width columns

Each table class (a subclass of `BaseTable` in `giglib/tables.py`) has a row class (a named
tuple) whose fields define the columns. The fixed-width columns are stored together in a numpy
structured array, `_datastore`, with one field per column. Columns are `int64` by default, with
some exceptions (e.g. `float64` for times, `uint32` for flags, and `int16` for chromosomes).

- **Preallocation and growth.** `_datastore` is preallocated (64 rows by default, or the size
  given in `initial_sizes`). `_data` is a view of its first `len(table)` rows. Adding a row
  writes into the next free row of `_datastore` and extends the `_data` view. When
  `_datastore` is full, it is replaced by one twice the size plus one row (so that a table
  preallocated with 0 rows can grow), or at most 2<sup>18</sup> rows larger, and the existing
  rows are copied across.
- **Row access.** `table[i]` creates a row object (a named tuple) from row `i`. This is
  convenient, but much slower than reading columns, so performance-critical code should use
  columns.
- **Column access.** Column properties (e.g. `tables.iedges.child`) return read-only views
  of `_data`. To keep this cheap, read-only views of each whole column of `_datastore` are created
  only when `_datastore` is *replaced* (detected in `BaseTable.__setattr__`), and each access
  slices one of these to the length of the table. This takes about 0.12 µs per access,
  compared with about 0.07 µs for a writable view.
- **Sorting** reorders `_datastore` in place (or into a new, exactly-sized array, with
  `sort(shrink_memory=True)`).

### Ragged columns

Columns with variable-length values (e.g. node and mutation `metadata`, individual `parents` and
`location`, and mutation `derived_state`) are stored in a Python list, `_extra_data`, with one
list of values per row. These are listed in the table class's `_extra_names`.

### Indexes

Tables and graphs maintain indexes, to avoid scanning whole tables: of the iedges for each child
(kept by the tables, for tracing up the graph), of the mutations for each node (kept by the
tables), of the iedges for each parent (only built when a `Graph` is created, for tracing down),
and of the sample IDs (cached when a `Graph` is created). How each is kept up to date, and when it
can be trusted, is in {ref}`sec_design_indexes`.

### Validity flags

The iedges table has a bitmask of {class}`~giglib.ValidityFlags`, each recording a guarantee about
the table (e.g. that iedges for each child are sorted, or that parents are older than children).
They are checked by {meth}`~giglib.Tables.validate`, which works on whole columns, and only checks
the rows added since it was last called (the table records how many rows have been checked).
Guarantees that depend on node times are tied to a version of the node table, which changes
when its existing rows change, so they are lost if node times are edited. Each table algorithm
checks for the guarantees it needs (using `Tables._require_iedge_flags()`). Creating a `Graph`
requires all of them. See {ref}`sec_validation`.

### Freezing

`Tables.freeze()` (called when creating a `Graph`) makes each `_datastore` non-writeable, and
prevents attributes being set on the tables, so a `Graph` is immutable. Freezing is permanent:
to edit, use `gig.dump_tables()`, which returns an editable copy (`Tables.copy()`). Every attempt to
edit frozen tables (adding rows, sorting, table algorithms, ...) raises the same error, saying so.

**No separate immutable type ({issue}`136`).** Here, freezing makes one unnecessary: `gig.tables`
is a frozen `Tables`, which refuses every edit with a clear error, so a second class mirroring the
reading parts of `Tables` would add more to keep consistent, for no extra safety. This is likely to
change with a compiled core ({ref}`sec_design_storage_core`), as it did in _tskit_. There, a tree
sequence's tables are held in C memory, so before version 1.0, `ts.tables` returned a copy (slow
for large tree sequences, and not even read-only). Since 1.0, it returns an
`ImmutableTableCollection`, a zero-copy, read-only view of that memory, and `ts.dump_tables()`
returns an editable copy. A compiled core could instead check a frozen flag in each editing method,
as now, but a read-only view type is the natural design. Either way, `gig.dump_tables()` would stay
the way to get editable tables.

## Public contract

These are the parts that code using _giglib_ may rely on, and so that any new implementation
must preserve:

| | Promise |
|---|---|
| Columns | Each column is available as a numpy array (e.g. `tables.iedges.child`), which cannot be edited in place |
| Rows | `table[i]` returns a row object with named fields; `len(table)` is the number of rows |
| Adding rows | `add_row()` returns the new row's ID, and refuses non-integer iedge values |
| Queries | Methods on tables return IDs (e.g. `ids_for_child`, `filter_nodes`); methods on a `Graph` return objects |
| Validity | `ValidityFlags`, `has_all_bitflags()`, `set_bitflag()` and `unset_bitflag()` |
| Immutability | A `Graph`, and the tables it wraps, cannot be changed; `gig.dump_tables()` returns an editable copy |
| Copying and comparing | `copy()` returns independent, unfrozen tables; `==` compares contents |

Everything else is internal, including `_datastore`, `_data`, `_extra_data`, preallocation and
growth, the index data structures, and the read-only views. Some parameters, such as
`initial_sizes` and `sort(shrink_memory=True)`, are public but only affect performance, so a new
implementation could accept and ignore them.

## Testing

Tests of implementation details (e.g. preallocated sizes, or the contents of the internal
indexes) are kept in `tests/test_implementation.py`. These are expected to be rewritten or
removed if the storage is reimplemented. All other tests should only use the public API, so
that they can check any new implementation. In particular, tests comparing with _tskit_ (e.g.
haplotypes against `ts.alignments()`, and round trips) are a good check of correctness that is
independent of the storage.

## Known limitations

- **Saving and loading are experimental.** Tables can be saved to, and loaded from, a Zarr
  file ({meth}`~giglib.Tables.dump`, {func}`giglib.load`), in a format that is versioned but
  not yet stable (see {ref}`sec_design_file_format`).
- **Ragged columns are Python lists,** which are slow and memory-hungry for large tables, and
  cannot be exposed as numpy arrays.
- **Adding rows is Python-speed** (about 3 µs per iedge, including optional validation), which
  limits forward simulations ({issue}`86`).
- **No bulk addition of rows.** An `add_rows()` method, which added many rows in one call
  (broadcasting values such as `flags=0`), was dropped when the tables were converted to numpy
  arrays in March 2024, and has not been reimplemented. A skipped test (`test_add_rows` in
  `tests/test_tables.py`) records the intended behaviour.
- **Row and `Graph` objects are created on every access.**
- **The parent index only exists on a `Graph`** (see {ref}`sec_design_indexes`).
- **Sequence lengths are not stored**, but derived: a genome's known length is the furthest
  position given by the iedges above or below it, or by the mutations above it (see
  {meth}`~giglib.Graph.sequence_length`). So positions at the end of a genome that nothing
  records are not part of its known length, and a node with no iedges or mutations has length 0.

(sec_design_storage_core)=

## Towards a bespoke core

**Status: Proposed.** The likely endpoint is a bespoke core, probably written in Rust (or
possibly C: see {ref}`below<sec_design_storage_language>`), with a Python API on top. It should
be able to:

- **Append rows fast,** with the incremental index and validity checks described above, since
  forward simulations add rows and run algorithms in alternation.
- **Append many rows at once,** from numpy arrays, growing the storage once.
- **Expose columns to Python without copying,** as read-only numpy arrays.
- **Store ragged columns** as a single data array plus offsets, as _tskit_ does.
- **Support interval queries efficiently,** e.g. finding the iedges above a node that overlap an
  interval ({issue}`71`), and maintain the parent index at the tables level.
- **Save and load,** in a documented file format (now Zarr v3, written from Python: see
  {ref}`sec_design_file_format`, which is independent of how the tables are stored in memory).
- **Freeze tables,** to give an immutable `Graph`.

(sec_design_storage_target)=

### Target scale

The aim is forward simulations of tens to hundreds of thousands of individuals, with structural
variants, for long enough to reach equilibrium (of the order of the population size, in
generations). With 100,000 diploids, there are 200,000 meioses per generation, so running
100,000 generations in about a day leaves **a few microseconds per meiosis**, for everything:
adding rows, placing crossovers, and simplifying. That is about what _tskit_'s tables and
simplification take now (about 7 µs per meiosis in the case below), so it is the budget against
which to judge each optimisation.

The cases `scaling_population` and `scaling_depth` of the
[evaluation scripts](https://github.com/hyanwong/giglib/tree/main/evaluation) measure the cost
per meiosis of the simplest forward simulation (no structural variants, a crossover in half the
children, simplified every 10 generations) as the population grows, and as the graph deepens,
and `extrapolate.py` combines them. On a laptop, with 100 to 3,000 genomes:

- **Adding rows** takes 3.5 to 7 µs per meiosis, whatever the size: already close to the budget.
- **Simplifying** takes about 20 µs per meiosis, whatever the population size, and grows slowly
  with the depth of the graph (to about 38 µs at 540 generations deep). It used to grow with the
  population size, which {pr}`273` fixed (see {ref}`sec_design_simplification_scaling`). It is
  about 15 times _tskit_'s (under 2 µs), being in Python.
- **Checking each crossover against the parents' homology** depends on how it is done. Listing
  every allowed crossover ({func}`~giglib.tools.recombination.allowed_crossovers`, which finds all
  the homology between the parents) takes about 300 µs per meiosis, whatever the population size,
  but grows with the depth of the graph (from 270 to 1,870 µs as it deepens from 20 to 540
  generations). Depth grows until simplification stops it, at about the time to the most recent
  common ancestor (about 2N generations for N haploid genomes), so in a large population this
  would be the largest cost by far. Sampling crossovers
  ({func}`~giglib.tools.recombination.sample_crossover`, see
  {ref}`sec_design_recombination_sampling`), which traces single lineages from a proposed break
  rather than whole genomes, takes about 50 µs per meiosis, whatever the population size, and
  grows much more slowly with the depth (from 48 to 81 µs).

Extrapolated to 100,000 genomes, at equilibrium (a depth of about 200,000 generations), listing
crossovers would take of the order of 0.1 s per meiosis, or hours per generation: about four
orders of magnitude over the budget. Sampling them would take about 220 µs per meiosis, and the
whole simulation about 320 µs (about 30 s per generation), with simplifying most of the rest
(about 160 µs): about two orders of magnitude over the budget. So, in order:

1. **Finding homology must not grow (much) with the depth of the graph:** done by sampling, as
   above, and stabbing single positions from a guess ({ref}`sec_design_finding_homology`), so the
   depth that matters is that of one lineage, which simplifying often keeps short. The homology
   index ({ref}`sec_design_homology_index`), which would make it a lookup, is deferred.
2. **Then a compiled core,** to bring the remaining costs (hundreds of microseconds per meiosis
   in Python, for sampling crossovers and simplifying) down to a few.

The extrapolation is only a rough guide: it fits a small range of sizes, and assumes that the
effects of population size and depth multiply. The genomes are short (10 kb) and have no
structural variants, so each sampled crossover is allowed at its first proposal: with
structural variants, or longer chains of homology to check, sampling costs more (see
{ref}`sec_design_recombination_stabbing`).

(sec_design_storage_language)=

### Language

The choice of language is discussed in {issue}`138`, and has not been made. The current
preference is Rust, mainly because memory allocation bugs are hard to track down in C (as in
_tskit_'s C library). Rust can also expose a C interface, which would make the core usable from
other languages (e.g. R). The issue also agrees that the Python side should be developed further
first, so that the core is designed around algorithms that have settled.

### Suggested path

Keep the public contract above fixed, and replace the storage behind it gradually:

1. **Python stays the reference implementation.** Develop and test new algorithms in Python,
   using the behaviour tests as the oracle for any later port.
2. **Move storage primitives first.** Start with creating tables, appending rows, validating,
   reading columns without copying, and saving and loading, one table at a time. Rewrite
   `tests/test_implementation.py` for the new storage, and check each step with the behaviour
   tests.
3. **Port algorithms only once they are stable,** and only if they need the speed or control
   over memory.
4. **Add a C interface last,** once the core has settled, as a thin layer for use from other
   languages.

### Open questions

- Rust or C ({issue}`138`)? Either way, is it better to build on _tskit_'s C tables (which also
  have Rust bindings), extending them for iedges and chromosomes, or to write a bespoke core
  from scratch? (The file format is now settled separately, as Zarr rather than _tskit_'s
  `kastore`: see {ref}`sec_design_file_format`.)
- Should the indexes currently built when a `Graph` is created (e.g. the parent index) be
  maintained, or built on demand, by the tables instead? See {ref}`sec_design_indexes` and {issue}`392`.
- Should bulk addition (`add_rows()`) be added to the current numpy storage, or wait for the
  core? For nodes and individuals it is simple (grow once, assign whole columns). For iedges,
  validation already works on blocks of new rows (see {ref}`sec_validation_incremental`), but the
  index of iedges for each child is updated one row at a time.
- How should metadata be handled (e.g. schemas, as in _tskit_)? One option is to keep each row's
  metadata in memory as raw bytes (its encoded JSON, as saved: see
  {ref}`sec_design_file_format`), in a single buffer with offsets, and decode it only when it is
  read, as _tskit_ does with its metadata codecs. Saving and loading would then copy the buffer,
  rather than encoding or decoding every row in a Python loop, which is now most of their cost
  for tables with metadata (e.g. 0.85 s to save and 0.58 s to load 200,000 nodes, each with a
  small dict, rather than 0.33 and 0.24 s with no metadata). The cost moves to each access, and
  to adding rows, which would encode (and check) the metadata once, when it is added. It would
  also suit a bespoke core, which would store metadata as bytes anyway.
