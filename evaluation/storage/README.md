# Storage and file formats

An investigation of how giglib could store its tables in memory (especially with a Rust
core, issue #138), and save them to files. **Nothing here is part of giglib**: there is no
public API to save or load, and no format has been adopted. The discussion, and the
results, are in the GitHub issue "A persistent file format for GIGs: Zarr, Arrow, kastore
or something else?".

Four things are easily confused, so they are kept apart here:

| Layer | What it is | Candidates |
|---|---|---|
| In-memory structure | how a live, growing table is held while a simulation adds rows | numpy structured array (now: an array of structs, AoS), numpy arrays per column (SoA), Rust `Vec` of structs or per column, Arrow builders |
| Columnar specification | how columns, ragged columns and nulls are laid out | Arrow's columnar format; _tskit_-style data + offsets |
| File format | the logical content of a file: names, types, attributes, versions | the draft GIG layout in [FORMAT.md](FORMAT.md) |
| Container / storage backend | what holds the bytes: one file, a directory, a zip, object storage | Zarr v3 (directory, zip, sharded), kastore, Arrow IPC, Parquet |

## Files

| File | Purpose |
|---|---|
| [FORMAT.md](FORMAT.md) | A draft logical layout for GIG files, independent of the container |
| `gigformat.py` | That layout (tables to columns and back, metadata codecs), and writers and readers for each container |
| `datasets.py` | GIGs to save: from giglib's simulators, and synthetic tables of 10k to 10M iedges |
| `formats.py` | Benchmarks of writing and reading files (writes `results/formats.json`) |
| `in_memory.py` | Benchmarks of in-memory layouts in Python (writes `results/in_memory.json`) |
| `rust/` | Benchmarks of in-memory layouts in Rust (`inmem`), and Zarr interoperability (`zarr_interop`) |
| `interop.py` | Checks that Rust (zarrs) and Python (zarr-python) read each other's Zarr stores (writes `results/interop.json`) |
| `summarise.py` | Prints the results as Markdown tables (as in `results/summary.md`) |
| `results/` | The results of the runs reported in the issue (committed, unlike `evaluation/results/`) |

## Running

Needs `pip install zarr pyarrow kastore msprime` (optional: they are not giglib
dependencies), and for the Rust benchmarks a Rust toolchain (stable, release builds).

```
(cd evaluation/storage/rust && cargo build --release)
evaluation/storage/rust/target/release/inmem > evaluation/storage/results/rust_in_memory.jsonl
python evaluation/storage/in_memory.py      # ~15 minutes
python evaluation/storage/formats.py        # ~30 minutes; writes ~10 GB of files to results/tmp
python evaluation/storage/interop.py
python evaluation/storage/summarise.py > evaluation/storage/results/summary.md
```

Each script has `--quick` for a smoke test. Run them one at a time, on an otherwise idle
machine. Use `--workdir` to write the files elsewhere, and delete them afterwards.

## Method

- **Same logical content in every container**: `gigformat.to_columns()` makes one set of
  arrays and attributes, which every container stores, and every reader gives back
  (checked bit for bit, and as equal `Tables` after `validate()`).
- **Times** are the median of 5 repeats (3 or 2 for the largest sizes), after an untimed
  warm-up, with the min and max recorded. Per-row costs are in ns per row; file speeds in
  MB/s of raw column data.
- **Peak memory** of writing and reading (1M and 10M iedges) is the maximum RSS of a fresh
  process, above that after importing the libraries (and loading the input, for writing).
- **Warm cache only**: the files have just been written, so are in the OS's page cache.
  Cold-cache reads need root to drop the cache (`purge` on macOS), so were not measured.
- **Like with like**: per-row additions are timed with the values ready, so the cost of
  making them is excluded; metadata encoding (to JSON) is timed apart from storing the
  bytes; Rust is timed without Python, and Python with its interpreter overhead.
- Seeds are fixed (see `datasets.py`). The machine, OS, Python and library versions and
  git SHA are recorded in each results file. The Rust build is `--release` (opt-level 3),
  with rustc 1.100.1, on the same machine (Apple M2, 24 GB, macOS 26.6).

## Zero-copy views into growable Rust storage

giglib's columns (e.g. `tables.iedges.child`) are numpy views of a storage array that is
replaced when the table grows. A view taken before then is safe but **stale**: numpy keeps
the old array alive, so it neither sees new rows nor later edits (`in_memory.py` checks
this). If a Rust core handed out numpy views of a `Vec`, growing the `Vec` would free the
memory under the view: a dangling pointer, unless one of these holds:

1. **Views only of frozen tables**: a `Graph`'s tables can't change, so zero-copy views of
   them are safe for as long as the `Graph` lives (the view keeps a reference to it).
   Mutable `Tables` could return copies (about 0.1 ms per million values).
2. **Refuse to grow while views exist**, as Python's `bytearray` does (`BufferError:
   Existing exports of data: object cannot be re-sized`), using the buffer protocol's
   export count. Safe, but a forgotten view would stop a simulation adding rows.
3. **Chunked storage** (as Arrow's record batches): finished chunks never move, so views
   of them stay valid, but a column spanning chunks must be copied to be contiguous.

(1) fits giglib's design, where a `Graph` is a frozen, validated view of tables.
