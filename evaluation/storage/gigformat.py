"""
A prototype of a container-independent layout for saving giglib tables, and writers and
readers for several containers (Zarr v3, kastore, Arrow IPC and Parquet). This is for
evaluating formats only: it is not part of giglib, and its layout is a draft (see
``FORMAT.md``).

The layout is a flat mapping from names such as ``"iedges/child"`` to 1-D little-endian
numpy arrays, plus a dict of attributes that can be written as JSON. Ragged columns are
stored as a data column and an offsets column (``"nodes/metadata"`` and
``"nodes/metadata_offset"``), as in tskit. Every container stores the same arrays, so they
can be compared like for like, and a reader returns the same mapping.
"""

import json
import os
import pathlib
import shutil

import numpy as np

FORMAT_NAME = "giglib"
FORMAT_VERSION = [0, 1]

# The fixed-width columns of each table, with their types (as in giglib.tables)
FIXED = {
    "nodes": {"time": "<f8", "flags": "<u4", "individual": "<i8"},
    "iedges": {
        "child": "<i8",
        "parent": "<i8",
        "child_left": "<i8",
        "child_right": "<i8",
        "parent_left": "<i8",
        "parent_right": "<i8",
        "child_chromosome": "<i2",
        "parent_chromosome": "<i2",
        "edge": "<i8",
    },
    "individuals": {"flags": "<u4"},
    "mutations": {"node": "<i8", "position": "<i8", "chromosome": "<i2", "time": "<f8"},
}
# The ragged columns of each table, with the type of their data. Each has an offsets
# column, "<name>_offset", of type <u8, with one more entry than the table has rows.
RAGGED = {
    "nodes": {"metadata": "u1"},
    "iedges": {},
    "individuals": {"location": "<f8", "parents": "<i8", "metadata": "u1"},
    "mutations": {"derived_state": "u1", "metadata": "u1"},
}
TABLES = list(FIXED)


# ---------------------------------------------------------------------------------------
# Metadata: giglib's metadata are Python objects. They are saved as bytes, with a codec
# per column, and never pickled. Anything that can't be saved exactly raises an error,
# rather than being changed silently (e.g. a tuple would come back as a list from JSON).
# ---------------------------------------------------------------------------------------


class MetadataError(ValueError):
    pass


def _check_json_value(value, where):
    """
    Raise MetadataError unless ``value`` is made only of types that come back
    unchanged from JSON (dicts with str keys, lists, str, int, finite float, bool, None)
    """
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not np.isfinite(value):
            raise MetadataError(f"{where}: {value!r} can't be written as JSON")
        return
    if isinstance(value, list):
        for v in value:
            _check_json_value(v, where)
        return
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise MetadataError(f"{where}: key {k!r} is not a str, and would come back as one from JSON")
            _check_json_value(v, where)
        return
    raise MetadataError(f"{where}: {type(value).__name__} {value!r} would not come back unchanged from JSON")


def encode_metadata(values, name, *, check=True):
    """
    Return (codec, data, offsets) for a list of metadata values:

    - "none" if every value is None (data is empty, and all offsets are 0);
    - "bytes" if every value is bytes;
    - "bytes-or-none" if every value is bytes or None: None is stored as empty bytes, so
      to tell it apart from ``b""`` (e.g. the metadata of rows from tskit), a
      ``<name>_null`` column (u1, one per row) records which rows are None;
    - "json" otherwise: each value as compact UTF-8 JSON, and None as empty bytes
      (which is never valid JSON, so it can't be confused with a value).

    With ``check``, each value is checked to come back unchanged from JSON. Returns
    (codec, data, offsets, null), where null is None unless the codec needs it.
    """
    null = None
    if all(v is None for v in values):
        return "none", np.zeros(0, dtype="u1"), np.zeros(len(values) + 1, dtype="<u8"), null
    if all(isinstance(v, bytes) for v in values):
        encoded = values
        codec = "bytes"
    elif all(v is None or isinstance(v, bytes) for v in values):
        null = np.fromiter((v is None for v in values), dtype="u1", count=len(values))
        encoded = [b"" if v is None else v for v in values]
        codec = "bytes-or-none"
    else:
        encoded = []
        for i, v in enumerate(values):
            if v is None:
                encoded.append(b"")
                continue
            if isinstance(v, bytes):
                raise MetadataError(f"{name} metadata row {i} is bytes, but other rows aren't")
            if check:
                _check_json_value(v, f"{name} metadata row {i}")
            encoded.append(json.dumps(v, separators=(",", ":"), allow_nan=False).encode())
        codec = "json"
    data, offsets = pack_bytes(encoded)
    return codec, data, offsets, null


def decode_metadata(codec, data, offsets, null=None):
    n = len(offsets) - 1
    if codec == "none":
        return [None] * n
    values = unpack_bytes(data, offsets)
    if codec == "bytes":
        return values
    if codec == "bytes-or-none":
        return [None if is_null else v for v, is_null in zip(values, null.tolist())]
    if codec == "json":
        return [json.loads(v) if v else None for v in values]
    raise ValueError(f"Unknown metadata codec {codec!r}")


def pack_bytes(values):
    lengths = np.fromiter((len(v) for v in values), dtype="<u8", count=len(values))
    offsets = np.zeros(len(values) + 1, dtype="<u8")
    np.cumsum(lengths, out=offsets[1:])
    data = np.frombuffer(b"".join(values), dtype="u1")
    return data, offsets


def unpack_bytes(data, offsets):
    buf = data.tobytes()
    off = offsets.tolist()
    return [buf[off[i] : off[i + 1]] for i in range(len(off) - 1)]


def pack_ragged(values, dtype):
    lengths = np.fromiter((len(v) for v in values), dtype="<u8", count=len(values))
    offsets = np.zeros(len(values) + 1, dtype="<u8")
    np.cumsum(lengths, out=offsets[1:])
    flat = [x for v in values for x in v]
    return np.array(flat, dtype=dtype), offsets


def unpack_ragged(data, offsets):
    off = offsets.tolist()
    data = data.tolist()
    return [tuple(data[off[i] : off[i + 1]]) for i in range(len(off) - 1)]


# ---------------------------------------------------------------------------------------
# Tables <-> columns
# ---------------------------------------------------------------------------------------


def to_columns(tables, *, check_metadata=True):
    """
    Return (columns, attrs) for a giglib Tables object: a dict mapping names to 1-D numpy
    arrays, and a dict of attributes that can be written as JSON
    """
    columns = {}
    attrs = {
        "format_name": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "time_units": tables.time_units,
        "allele_complements": dict(tables.allele_complements),
    }
    codec, data, _, _ = encode_metadata([tables.metadata], "top-level", check=check_metadata)
    attrs["metadata_codec"] = codec
    # The top-level metadata is small, so it is kept in the attributes, as text
    attrs["metadata"] = data.tobytes().decode() if codec == "json" else None
    if codec not in ("none", "json"):
        raise MetadataError("Top-level metadata as bytes is not supported by this prototype")
    for table_name in TABLES:
        table = getattr(tables, table_name)
        for col, dtype in FIXED[table_name].items():
            # A structured array's column is a strided view, so this copies it
            columns[f"{table_name}/{col}"] = np.ascontiguousarray(table._data[col], dtype=dtype)
        extra = table._extra_data if RAGGED[table_name] else None
        for j, (col, dtype) in enumerate(RAGGED[table_name].items()):
            values = [row[j] for row in extra]
            if col == "metadata":
                codec, data, offsets, null = encode_metadata(values, f"{table_name}", check=check_metadata)
                attrs[f"{table_name}/metadata_codec"] = codec
                if null is not None:
                    columns[f"{table_name}/metadata_null"] = null
            elif col == "derived_state":
                data, offsets = pack_bytes([v.encode() for v in values])
            else:
                data, offsets = pack_ragged(values, dtype)
            columns[f"{table_name}/{col}"] = data
            columns[f"{table_name}/{col}_offset"] = offsets
    return columns, attrs


def from_columns(columns, attrs):
    """
    Build a giglib Tables object from columns and attributes made by ``to_columns``.
    The tables are not validated (call ``validate()``)
    """
    import giglib

    if attrs["format_name"] != FORMAT_NAME or attrs["format_version"][0] != FORMAT_VERSION[0]:
        raise ValueError("Not a giglib file of a version this code can read")
    tables = giglib.Tables(time_units=attrs["time_units"])
    tables.allele_complements = attrs["allele_complements"]
    tables.metadata = None if attrs["metadata"] is None else json.loads(attrs["metadata"])
    for table_name in TABLES:
        table = getattr(tables, table_name)
        n = len(columns[f"{table_name}/{next(iter(FIXED[table_name]))}"])
        rows = np.empty(n, dtype=table._datastore.dtype)
        for col in FIXED[table_name]:
            rows[col] = columns[f"{table_name}/{col}"]
        extra = None
        if RAGGED[table_name]:
            per_column = []
            for col in RAGGED[table_name]:
                data, offsets = columns[f"{table_name}/{col}"], columns[f"{table_name}/{col}_offset"]
                if col == "metadata":
                    codec = attrs[f"{table_name}/metadata_codec"]
                    null = columns.get(f"{table_name}/metadata_null")
                    per_column.append(decode_metadata(codec, data, offsets, null))
                elif col == "derived_state":
                    per_column.append([v.decode() for v in unpack_bytes(data, offsets)])
                else:
                    per_column.append(unpack_ragged(data, offsets))
            extra = [list(row) for row in zip(*per_column)]
        table._append_rows(rows, extra)
    return tables


def raw_bytes(columns):
    return sum(a.nbytes for a in columns.values())


# ---------------------------------------------------------------------------------------
# Containers. Each has write(path, columns, attrs, **options) and
# read(path, names=None, rows=None) -> (columns, attrs), where ``rows`` is a slice of
# rows, for fixed-width columns only.
# ---------------------------------------------------------------------------------------


def _remove(path):
    path = pathlib.Path(path)
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def disk_usage(path):
    """Total size in bytes, and number of files, of a file or directory"""
    path = pathlib.Path(path)
    if path.is_file():
        return path.stat().st_size, 1
    total = files = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
            files += 1
    return total, files


class Zarr:
    """
    Zarr v3: a group per table, an array per column, attributes in the root group.
    ``store`` is "dir" (a directory) or "zip" (a single zip file). With ``shard``, each
    array is a single shard of ``chunk``-row inner chunks (one file per array).
    """

    name = "zarr"

    def __init__(self, store="dir", compression="zstd", chunk=2**16, shard=False):
        self.store, self.compression, self.chunk, self.shard = store, compression, chunk, shard

    @property
    def variant(self):
        return f"{self.store}-{self.compression}-chunk{self.chunk}" + ("-sharded" if self.shard else "")

    def _compressors(self):
        from zarr.codecs import BloscCodec, ZstdCodec

        if self.compression == "none":
            return None
        if self.compression == "zstd":
            return [ZstdCodec(level=3)]
        if self.compression == "lz4":
            return [BloscCodec(cname="lz4", clevel=5, shuffle="shuffle")]
        if self.compression == "zstd-shuffle":
            return [BloscCodec(cname="zstd", clevel=3, shuffle="shuffle")]
        raise ValueError(self.compression)

    def _open_store(self, path, mode):
        import zarr

        if self.store == "zip":
            return zarr.storage.ZipStore(path, mode=mode)
        return zarr.storage.LocalStore(path, read_only=(mode == "r"))

    def write(self, path, columns, attrs):
        import zarr

        _remove(path)
        store = self._open_store(path, "w")
        root = zarr.open_group(store, mode="w", zarr_format=3, attributes=attrs)
        groups = {}
        for name, data in columns.items():
            table, col = name.split("/")
            if table not in groups:
                groups[table] = root.create_group(table)
            n = len(data)
            chunk = max(1, min(self.chunk, n))
            shards = None
            if self.shard:
                shards = (max(chunk, -(-n // chunk) * chunk),)
            arr = groups[table].create_array(
                col,
                shape=(n,),
                dtype=data.dtype,
                chunks=(chunk,),
                shards=shards,
                compressors=self._compressors(),
                fill_value=0,
            )
            if n:
                arr[:] = data
        store.close()

    def read(self, path, names=None, rows=None):
        import zarr

        store = self._open_store(path, "r")
        root = zarr.open_group(store, mode="r", zarr_format=3)
        attrs = dict(root.attrs)
        out = {}
        if names is None:
            names = [f"{t}/{a}" for t, g in root.groups() for a in g.array_keys()]
        for name in names:
            arr = root[name]
            out[name] = arr[rows] if rows is not None else arr[:]
        store.close()
        return out, attrs


class Kastore:
    """kastore: a single file of named, uncompressed arrays; attributes as JSON bytes"""

    name = "kastore"
    variant = "file-none"
    compression = "none"

    def write(self, path, columns, attrs):
        import kastore

        data = dict(columns)
        data["attrs"] = np.frombuffer(json.dumps(attrs).encode(), dtype="u1")
        kastore.dump(data, path)

    def read(self, path, names=None, rows=None):
        import kastore

        # read_all=False memory-maps the file, and reads arrays only when asked for
        store = kastore.load(path, read_all=False)
        attrs = json.loads(bytes(store["attrs"]))
        if names is None:
            names = [k for k in store if k != "attrs"]
        out = {name: (store[name][rows].copy() if rows is not None else np.array(store[name])) for name in names}
        store.close()
        return out, attrs


def _arrow_tables(columns, attrs):
    """One Arrow table per giglib table: ragged columns as (large) binary or list arrays"""
    import pyarrow as pa

    tables = {}
    for table_name in TABLES:
        arrays, names = [], []
        for col in FIXED[table_name]:
            arrays.append(pa.array(columns[f"{table_name}/{col}"]))
            names.append(col)
        n = len(columns[f"{table_name}/{next(iter(FIXED[table_name]))}"])
        for col, dtype in RAGGED[table_name].items():
            data = columns[f"{table_name}/{col}"]
            if dtype == "u1":
                offsets = pa.py_buffer(columns[f"{table_name}/{col}_offset"].view("<i8"))
                typ = pa.large_string() if col == "derived_state" else pa.large_binary()
                arr = pa.Array.from_buffers(typ, n, [None, offsets, pa.py_buffer(data)])
            else:
                arr = pa.LargeListArray.from_arrays(
                    pa.array(columns[f"{table_name}/{col}_offset"].view("<i8")), pa.array(data)
                )
            arrays.append(arr)
            names.append(col)
        # Optional columns (e.g. "metadata_null")
        for name, data in columns.items():
            t, col = name.split("/")
            if t == table_name and col not in FIXED[t] and col not in RAGGED[t] and not col.endswith("_offset"):
                arrays.append(pa.array(data))
                names.append(col)
        table = pa.Table.from_arrays(arrays, names=names)
        if table_name == "nodes":
            table = table.replace_schema_metadata({"giglib": json.dumps(attrs)})
        tables[table_name] = table
    return tables


def _from_arrow_table(table_name, table, names, out):
    """Add the columns of an Arrow table to ``out``, in the layout's form"""
    for col in table.column_names:
        if names is not None and not any(
            n == f"{table_name}/{col}" or n == f"{table_name}/{col}_offset" for n in names
        ):
            continue
        arr = table.column(col).combine_chunks()
        if col not in RAGGED[table_name]:
            out[f"{table_name}/{col}"] = arr.to_numpy(zero_copy_only=False)
            continue
        bufs = arr.buffers()
        offsets = np.frombuffer(bufs[1], dtype="<i8")[arr.offset : arr.offset + len(arr) + 1]
        if RAGGED[table_name][col] == "u1":
            data = np.frombuffer(bufs[2], dtype="u1") if bufs[2] is not None else np.zeros(0, "u1")
        else:
            data = arr.values.to_numpy(zero_copy_only=False)
        start = int(offsets[0]) if len(offsets) else 0
        out[f"{table_name}/{col}"] = data[start : int(offsets[-1])] if len(offsets) else data[:0]
        out[f"{table_name}/{col}_offset"] = (offsets - start).astype("<u8")


class ArrowIPC:
    """Arrow IPC files (Feather v2): a directory with one file per table"""

    name = "arrow-ipc"

    def __init__(self, compression="none", memory_map=True):
        self.compression, self.memory_map = compression, memory_map

    @property
    def variant(self):
        return f"dir-{self.compression}" + ("-mmap" if self.memory_map else "")

    def write(self, path, columns, attrs):
        import pyarrow as pa

        _remove(path)
        os.makedirs(path)
        compression = None if self.compression == "none" else self.compression
        options = pa.ipc.IpcWriteOptions(compression=compression)
        for table_name, table in _arrow_tables(columns, attrs).items():
            with pa.OSFile(os.path.join(path, f"{table_name}.arrow"), "wb") as sink:
                with pa.ipc.new_file(sink, table.schema, options=options) as writer:
                    writer.write_table(table, max_chunksize=2**20)

    def read(self, path, names=None, rows=None):
        import pyarrow as pa

        out = {}
        attrs = None
        for table_name in TABLES:
            if names is not None and not any(n.startswith(table_name + "/") for n in names) and table_name != "nodes":
                continue
            file = os.path.join(path, f"{table_name}.arrow")
            source = pa.memory_map(file, "r") if self.memory_map else pa.OSFile(file, "rb")
            reader = pa.ipc.open_file(source)
            if table_name == "nodes":
                attrs = json.loads(reader.schema.metadata[b"giglib"])
                if names is not None and not any(n.startswith("nodes/") for n in names):
                    continue
            if names is not None:
                cols = sorted(
                    {n.split("/")[1].removesuffix("_offset") for n in names if n.startswith(table_name + "/")}
                )
                table = reader.read_all().select(cols)
            else:
                table = reader.read_all()
            if rows is not None:
                table = table.slice(rows.start, rows.stop - rows.start)
            _from_arrow_table(table_name, table, names, out)
        return out, attrs


class Parquet:
    """Parquet: a directory with one file per table"""

    name = "parquet"

    def __init__(self, compression="snappy", row_group_size=2**20):
        self.compression, self.row_group_size = compression, row_group_size

    @property
    def variant(self):
        return f"dir-{self.compression}-rg{self.row_group_size}"

    def write(self, path, columns, attrs):
        import pyarrow.parquet as pq

        _remove(path)
        os.makedirs(path)
        for table_name, table in _arrow_tables(columns, attrs).items():
            pq.write_table(
                table,
                os.path.join(path, f"{table_name}.parquet"),
                compression=self.compression,
                row_group_size=self.row_group_size,
            )

    def read(self, path, names=None, rows=None):
        import pyarrow.parquet as pq

        out = {}
        attrs = None
        for table_name in TABLES:
            if names is not None and not any(n.startswith(table_name + "/") for n in names) and table_name != "nodes":
                continue
            file = pq.ParquetFile(os.path.join(path, f"{table_name}.parquet"))
            if table_name == "nodes":
                attrs = json.loads(file.schema_arrow.metadata[b"giglib"])
                if names is not None and not any(n.startswith("nodes/") for n in names):
                    continue
            cols = None
            if names is not None:
                cols = sorted(
                    {n.split("/")[1].removesuffix("_offset") for n in names if n.startswith(table_name + "/")}
                )
            if rows is not None:
                # Read only the row groups that hold the rows
                first, last = rows.start // self.row_group_size, (rows.stop - 1) // self.row_group_size
                table = file.read_row_groups(list(range(first, last + 1)), columns=cols)
                table = table.slice(rows.start - first * self.row_group_size, rows.stop - rows.start)
            else:
                table = file.read(columns=cols)
            _from_arrow_table(table_name, table, names, out)
        return out, attrs


def same_columns(a, b):
    """Whether two mappings of columns are identical, bit for bit (so NaN == NaN)"""
    if set(a) != set(b):
        return False
    for name in a:
        x, y = np.asarray(a[name]), np.asarray(b[name])
        if x.dtype.newbyteorder("<") != y.dtype.newbyteorder("<") or x.shape != y.shape:
            return False
        if x.tobytes() != y.astype(x.dtype).tobytes():
            return False
    return True
