# A logical layout for saving GIGs (draft)

**Status: proposed, for discussion.** This is the layout that `gigformat.py` writes, so
that formats can be compared with the same content. It is not adopted, and giglib has no
public API to save or load tables yet.

The layout is **independent of the container**: it is a set of named, one-dimensional,
little-endian arrays, plus a few attributes that can be written as JSON. Each container
maps it in the obvious way:

| Container | A column `iedges/child` is | Attributes are |
|---|---|---|
| Zarr v3 | the array `child` in the group `iedges` | the root group's attributes |
| kastore | the key `iedges/child` (as in _tskit_'s `.trees` files) | JSON, as a `u1` array under the key `attrs` |
| Arrow IPC / Parquet | the column `child` of the table `iedges` (one file per table); a ragged column is one `large_binary`, `large_string` or `large_list` column | JSON, in the schema metadata of `nodes` |

## What is saved

- **Saving `Tables`** is the primitive: every row of every table, in order, and the
  attributes. Row IDs are row indexes, so the order of the rows is part of the content;
  a file does not imply that the tables are sorted, or valid.
- **Saving a `Graph`** saves its tables. Loading gives `Tables`, which are validated as
  usual to make a `Graph` (but see "Validity flags" below).
- **Checkpointing** a simulation saves its tables as they are (perhaps not yet valid), and
  its own state in the top-level metadata, under its own key. A checkpoint is often
  written many times as the tables grow, so a container that can append rows cheaply
  (Zarr, or an Arrow IPC stream) avoids rewriting the whole file each time.

## Identification and versions

| Attribute | Value |
|---|---|
| `format_name` | `"giglib"` |
| `format_version` | `[major, minor]`, e.g. `[0, 1]` |

A reader refuses a file with an unknown `format_name` or a greater `major` version. A
`minor` version only adds columns or attributes, which older readers ignore: so readers
must ignore columns and attributes they don't know.

## Tables and columns

Types are numpy-style: `<i8` is a little-endian signed 64-bit integer, `u1` an unsigned
byte, etc. They are those of giglib's tables now.

| Table | Column | Type | Notes |
|---|---|---|---|
| `nodes` | `time` | `<f8` | |
| | `flags` | `<u4` | bits 0-9 as _tskit_, 10-15 giglib, 16-31 tools and applications |
| | `individual` | `<i8` | -1 (`NULL`) if none |
| | `metadata`, `metadata_offset` | `u1`, `<u8` | ragged; see "Metadata" |
| `iedges` | `child`, `parent` | `<i8` | node IDs |
| | `child_left`, `child_right` | `<i8` | the interval in the child's coordinates |
| | `parent_left`, `parent_right` | `<i8` | the interval in the parent's coordinates; `parent_left > parent_right` for an inversion |
| | `child_chromosome`, `parent_chromosome` | `<i2` | non-negative chromosome IDs |
| | `edge` | `<i8` | -1 (`NULL`) if none |
| `individuals` | `flags` | `<u4` | |
| | `location`, `location_offset` | `<f8`, `<u8` | ragged; an empty location has no values |
| | `parents`, `parents_offset` | `<i8`, `<u8` | ragged; an individual without parents has none |
| | `metadata`, `metadata_offset` | `u1`, `<u8` | ragged |
| `mutations` | `node` | `<i8` | |
| | `position` | `<i8` | in the node's coordinates |
| | `chromosome` | `<i2` | |
| | `time` | `<f8` | `UNKNOWN_TIME` (a particular NaN) is kept bit for bit |
| | `derived_state`, `derived_state_offset` | `u1`, `<u8` | ragged, UTF-8 |
| | `metadata`, `metadata_offset` | `u1`, `<u8` | ragged |

This keeps what makes a GIG different from a tree sequence: the child's and the parent's
coordinates of each iedge (so shifts, duplications and deletions), inversions (the
order of the parent's coordinates), several chromosomes in each genome, and mutations
that belong to a node and a position, without a site table.

A **ragged column** `x` is stored as `x` (the values of all rows, concatenated) and
`x_offset` (one more entry than the table has rows, starting at 0 and non-decreasing,
ending at `len(x)`): row `i` has `x[x_offset[i]:x_offset[i + 1]]`, as in _tskit_. Arrow
has the same layout natively (with signed offsets).

## Attributes

| Attribute | Value |
|---|---|
| `time_units` | a string, e.g. `"generations"` (default `"unknown"`) |
| `allele_complements` | a JSON object mapping each allele to its complement |
| `metadata`, `metadata_codec` | the top-level metadata (see below), as JSON text |
| `<table>/metadata_codec` | the codec of each table's row metadata |

## Metadata

giglib's metadata are Python objects. They are saved as bytes, never with pickle (which
is unsafe to load, and tied to Python), and anything that can't be saved exactly
**raises an error** rather than being changed silently. Each metadata column has one
codec:

| Codec | Rows are | `None` is |
|---|---|---|
| `none` | all `None` (no data are stored) | every row |
| `bytes` | all `bytes` | not allowed |
| `bytes-or-none` | `bytes` or `None` | empty bytes, with a `metadata_null` column (`u1`, 1 for `None`), as `None` and `b""` both occur (e.g. in tables converted from _tskit_) |
| `json` | values that come back unchanged from JSON: dicts with str keys, lists, str, int, finite float, bool, `None` | empty bytes (never valid JSON) |

So a tuple, a dict with int keys, a NaN or a numpy array in metadata is an error, with
the row number: JSON would bring it back as something else (a tuple as a list, a key as a
str). Note that giglib's own `sim_single_origin` puts tuples in node metadata, so it could
not be saved as it is (and `to_tree_sequence` turns them into lists now, silently).
Checking every value costs about as much as encoding it.

A metadata schema (as in _tskit_) could be added later as an attribute
`<table>/metadata_schema`, e.g. to allow struct-encoded metadata; it isn't needed for
JSON.

## Absent, empty and null values

- IDs that refer to nothing are `NULL` (-1), as now.
- An unknown time is `UNKNOWN_TIME`, a NaN that is kept bit for bit.
- An empty ragged value (no location, no parents, empty bytes) has no entries.
- `None` metadata is as in the table above.

## Validity flags and indexes

Indexes (e.g. the iedges of each child, or the `Graph`'s index of parents) are **not
saved**: they are rebuilt when loading, which costs about as much as reading the rows
(see the results). Saving them would tie the file to the in-memory design.

Validity flags could be saved as an optional cache, e.g. an attribute
`iedges/valid_flags`: loading could then skip `validate()`, which costs more than
loading. But a file can be edited, or written by other code, so a reader should only
trust them if asked to (e.g. `load(path, trust_flags=True)`), and check them otherwise.

## Provenance

giglib has no provenance table yet. A `provenances` table, as in _tskit_ (a timestamp and
a JSON record of each step), would fit this layout as two ragged columns.

## Open questions

- Should IDs be 32-bit, as in _tskit_ (halving the size of the iedge table), or stay
  64-bit as in giglib's tables now?
- Should chromosome lengths be stored (see giglib issue #158)?
- Should a GIG file be one file (Zarr in a zip, or kastore), or a directory?
