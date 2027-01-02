(sec_design_file_format)=

# The file format

**Status: Implemented (experimental).** Tables are saved to a Zarr v3 store by
{meth}`~giglib.Tables.dump` (or {meth}`~giglib.Graph.dump`), and loaded by
{meth}`~giglib.Tables.load` (or {func}`giglib.load`). The format is versioned, but there is
no promise yet that a file can be loaded by another version of giglib.
Related: {issue}`387` (the comparison of formats that led to this), {issue}`138` (a Rust or C
core), {issue}`158` (chromosome lengths).

## Summary

- A GIG is saved as a set of **named, one-dimensional arrays** (the columns of its tables)
  and a few **attributes**, which can be written as JSON. This is the format. It is defined
  independently of how giglib holds its tables in memory, so a future core (e.g. in Rust,
  storing each column as an array) can read and write the same files.
- The arrays are held in a **Zarr v3** store: by default a single zip file, but any Zarr
  store can be used (e.g. a directory). How the arrays are chunked and compressed are
  storage choices, not part of the format.
- **Metadata is saved as JSON.** It must be made of values that JSON loads unchanged, and
  anything else raises an error when saving: nothing is changed silently, and nothing is
  pickled.
- **Indexes and validity flags are not saved.** The indexes are rebuilt when loading, and the
  flags are set only by validating the loaded tables (which {func}`giglib.load` does), so a file
  can't claim properties that its contents don't have.

## Why Zarr

{issue}`387` compared Zarr v3, Arrow IPC, Parquet and kastore (and the scripts and results are
in `evaluation/storage/` on the `storage-format-investigation` branch). Zarr was chosen as the
only container for now because it:

- is a language-independent specification, with mature Python (zarr-python) and Rust (zarrs)
  implementations that read each other's files, bit for bit;
- compresses arrays in chunks, so parts of an array can be read, and arrays can be appended
  to (e.g. for checkpoints);
- can be a single file (a zip store), or a directory, or object storage;
- is used near giglib already: tszip stores _tskit_ files in Zarr, as does VCF Zarr.

Arrow, Parquet and kastore are not dependencies. Arrow remains the likely way to exchange
columns in memory (e.g. from a future Rust core), which is a separate question from the file
format. Zarr is an **optional** dependency (`pip install giglib[zarr]`), needed only to save
and load.

## Identification and versions

The root group of the store has these attributes:

| Attribute | Value |
|---|---|
| `format_name` | `"giglib"` |
| `format_version` | `[major, minor]`, now `[0, 3]` |

While the major version is 0, the format is **experimental**: giglib only loads files of the
exact version it writes, and raises {class}`~giglib.FileFormatError` otherwise. Once the
format is stable, a reader will load any file with the same major version, ignoring arrays
and attributes it doesn't know (which a new minor version may add).

## Tables and columns

Each table is a group in the store (`nodes`, `iedges`, `individuals`, `mutations` and
`provenances`), with
an array for each column. Every row is saved, in order (as IDs are row numbers), so a file
doesn't imply that the tables are sorted, or valid. The types are part of the format (`<i8`
is a little-endian 64-bit signed integer, `u1` an unsigned byte, and so on):

| Table | Array | Type | Notes |
|---|---|---|---|
| `nodes` | `time` | `<f8` | can be `inf` |
| | `flags` | `<u4` | |
| | `individual` | `<i8` | `-1` (`NULL`) if none |
| | `metadata`, `metadata_offset` | `u1`, `<u8` | ragged: JSON |
| `iedges` | `child`, `parent` | `<i8` | |
| | `child_left`, `child_right` | `<i8` | the interval in the child's coordinates |
| | `parent_left`, `parent_right` | `<i8` | the interval in the parent's coordinates (`parent_left > parent_right` for an inversion) |
| | `child_chromosome`, `parent_chromosome` | `<i2` | |
| | `edge` | `<i8` | `-1` (`NULL`) if none |
| `individuals` | `flags` | `<u4` | |
| | `location`, `location_offset` | `<f8`, `<u8` | ragged: no values for no location |
| | `parents`, `parents_offset` | `<i8`, `<u8` | ragged: no values for no parents |
| | `metadata`, `metadata_offset` | `u1`, `<u8` | ragged: JSON |
| `mutations` | `node`, `position` | `<i8` | |
| | `chromosome` | `<i2` | |
| | `time` | `<f8` | {data}`~giglib.UNKNOWN_TIME` is kept bit for bit |
| | `flags` | `<u4` | e.g. {data}`~giglib.MUTATION_IS_MARK` |
| | `derived_state`, `derived_state_offset` | `u1`, `<u8` | ragged: UTF-8 |
| | `metadata`, `metadata_offset` | `u1`, `<u8` | ragged: JSON |
| `provenances` | `timestamp`, `timestamp_offset` | `u1`, `<u8` | ragged: UTF-8 (ISO 8601) |
| | `record`, `record_offset` | `u1`, `<u8` | ragged: UTF-8 (JSON, as _tskit_'s provenance records) |

This keeps everything that makes a GIG different from a tree sequence: both coordinates of
each iedge (so shifts, duplications, deletions and inversions), several chromosomes, and
mutations on nodes and positions, with no site table.

A **ragged column** is saved as two arrays, as in _tskit_: the values of all rows,
concatenated, and an offsets array with one more entry than the table has rows, starting at 0,
never decreasing, and ending at the number of values. Row `i` has the values from
`offset[i]` to `offset[i + 1]`. The provenance table has only ragged columns, so its number of
rows is given by its offsets.

The other attributes of the root group are the properties of the tables as a whole:

| Attribute | Value |
|---|---|
| `time_units` | a string, e.g. `"generations"` |
| `allele_complements` | an object mapping each allele to its complement (a string) |
| `metadata` | the top-level metadata (a JSON value, `null` for `None`) |

## Metadata

giglib's metadata can be any Python object in memory, but a file must hold something that
other programs (and languages) can read, so it is saved as JSON: the metadata of each row as
JSON text (with `None` as `null`), and the top-level metadata as an attribute. A value can be
saved only if JSON loads it **unchanged**: it must be `None`, or made of `bool`, `int`,
`float` (finite), `str`, `list`, and `dict` with `str` keys, and nothing else (not even
subclasses, such as numpy numbers). So these raise an error naming the table and row:

- a tuple (which JSON would load as a list), or a dict with keys that aren't strings (which
  would be loaded as strings);
- `NaN` or infinity (which standard JSON can't hold);
- `bytes`, numpy arrays or numbers, sets, or any other object.

Pickle is never used: loading a pickle can run arbitrary code, and is tied to Python.

**Why not allow bytes?** _tskit_ stores metadata as bytes, decoded by a schema for each table,
and a table without a schema gives `b""` for a row without metadata. Rather than add a second
encoding to the format, {meth}`~giglib.Tables.from_tree_sequence` now turns `b""` (in a
table without a schema) into `None`, which is what it means, and which
{meth}`~giglib.Graph.to_tree_sequence` writes back as `b""`. Non-empty bytes from a table
without a schema (rare) are kept in memory, but can't be saved. Similarly,
`sim_single_origin` (see {ref}`sec_tools_simulation_single_origin`) records its events as lists,
rather than tuples, so that its GIGs can be saved.

**Why check when saving, rather than when adding rows?** Checking each row as it is added
would cost about as much as encoding it, and would break code that keeps other objects in
metadata while it works, so the contract only applies to saving. A long simulation that
saves its tables should save early, to find out.

## What is not saved

- **Indexes** (e.g. of the iedges of each child, or a `Graph`'s index of parents) are rebuilt
  when loading, from the rows.
- **Validity flags** are not saved: {meth}`~giglib.Tables.load` gives unvalidated tables
  (so that tables saved part way through a simulation, which needn't be valid, can be
  loaded), and {func}`giglib.load` validates them as {meth}`~giglib.Tables.graph` does.
  Saving the flags could save time when loading a large GIG, but a file can be edited or
  written by other code, so they would have to be trusted only on request.

## Storage choices

These affect how the arrays are stored, but not what a file contains, so they can change
without changing the format version:

- a path is written as a **zip store**: a single file (with the extension `.gig` by convention,
  rather than `.zip`, so that it is recognised as a GIG), convenient to share, but which can't be
  appended to. Any other Zarr store can be passed instead, e.g. a `zarr.storage.LocalStore`
  for a directory;
- arrays are split into **chunks** of up to 2{sup}`20` values, compressed with zarr's default
  compressor (zstd). The comparison in {issue}`387` found larger chunks faster to write and read
  with zarr-python, and that sharding is mainly useful to reduce the number of files in a
  directory store.

These have not been tuned, and options to choose them may be added later.

## Limitations and open questions

- Saving and loading are at Python speed: encoding and decoding metadata is most of the cost
  of a large GIG (1–2 µs per row), and zarr-python has a fixed cost per array (tens of
  milliseconds for a small GIG).
- A whole GIG is saved or loaded at once. There is no lazy access to a file, and no appending
  to a saved file (e.g. for checkpoints).
- Should IDs be 32-bit, as in _tskit_ (making the iedge table about 40% smaller)?
- Should chromosome lengths be stored ({issue}`158`)?
- Should metadata schemas (as in _tskit_) be supported, e.g. to save struct-encoded metadata,
  or bytes?
