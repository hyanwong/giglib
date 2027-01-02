"""
Saving tables to files, and loading them (experimental): see :ref:`sec_design_file_format`.

The file format has two parts, kept separate here:

- the **logical schema**: the arrays and attributes that a GIG is saved as (the tables'
  columns, with ragged columns as data and offsets, and metadata as JSON). This is the
  format, and changing it changes :data:`FORMAT_VERSION`;
- the **container**: a Zarr v3 store (a zip file by default), and how its arrays are
  chunked and compressed. These are storage choices, which don't change the content of
  a file, and can change without changing the format version.
"""

import json
import math
import os
import stat
import uuid
import zipfile

import numpy as np

FORMAT_NAME = "giglib"
#: The version of the file format, as (major, minor). The format is experimental: a file
#: can only be loaded by a version of giglib that writes the same format version.
FORMAT_VERSION = (0, 3)

# The logical schema. The fixed-width columns of each table, with their types, which
# are part of the format (not taken from the in-memory tables)
COLUMNS = {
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
    "mutations": {"node": "<i8", "position": "<i8", "chromosome": "<i2", "time": "<f8", "flags": "<u4"},
    "provenances": {},
}
# The ragged columns of each table, with the type of their values. Each is saved as two
# arrays: "<column>" (the values of all rows, concatenated) and "<column>_offset" (of
# type <u8, with one more entry than the table has rows): row i has the values
# column[offset[i]:offset[i + 1]]. Strings are UTF-8, and metadata is JSON (as UTF-8).
# A table with no fixed-width columns (provenances) has as many rows as its offsets, less one.
RAGGED = {
    "nodes": {"metadata": "u1"},
    "iedges": {},
    "individuals": {"location": "<f8", "parents": "<i8", "metadata": "u1"},
    "mutations": {"derived_state": "u1", "metadata": "u1"},
    "provenances": {"timestamp": "u1", "record": "u1"},
}
# The ragged columns that hold strings (the other "u1" columns are metadata)
STRINGS = {"derived_state", "timestamp", "record"}
OFFSET_TYPE = "<u8"

# Storage choices, which are not part of the format: the number of values in each chunk
# of an array (compression is zarr's default)
CHUNK_SIZE = 2**20


class FileFormatError(ValueError):
    """
    Raised when a file can't be loaded, because it isn't a giglib file, or is
    malformed, or has a format version that this version of giglib can't read.
    """


# ---------------------------------------------------------------------------------------
# Metadata, as JSON
# ---------------------------------------------------------------------------------------


def _check_json(value, where):
    """
    Raise a ValueError unless ``value`` would be loaded from JSON unchanged: made only of
    None, bool, int, float (finite), str, list, and dict with str keys, and nothing else
    (not even subclasses, e.g. numpy numbers, which would be loaded as Python numbers)
    """
    try:
        _check_json_items(value, where)
    except RecursionError:
        raise ValueError(f"Cannot save {where}: it is nested too deeply, or contains itself") from None


def _check_json_items(value, where):
    kind = type(value)
    if value is None or kind in (bool, int, str):
        return
    if kind is float:
        if not np.isfinite(value):
            raise ValueError(f"Cannot save {where}: {value!r} can't be saved as JSON")
        return
    if kind is list:
        for item in value:
            _check_json_items(item, where)
        return
    if kind is dict:
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"Cannot save {where}: dict key {key!r} is not a str (it would be loaded as one)")
            _check_json_items(item, where)
        return
    reason = {
        tuple: "it would be loaded as a list",
        bytes: "bytes can't be saved as JSON",
    }.get(kind, "only None, bool, int, float, str, list and dict (with str keys) can be saved")
    raise ValueError(f"Cannot save {where}: it contains {value!r}, of type {kind.__name__} ({reason})")


def encode_json(value, where):
    """
    Return ``value`` as JSON (UTF-8 bytes), checking that it would be loaded unchanged
    (raising a ValueError naming ``where`` otherwise)
    """
    _check_json(value, where)
    try:
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    except ValueError as e:  # e.g. an int with too many digits to convert to a str
        raise ValueError(f"Cannot save {where}: {e}") from e


def _reject_constant(name):
    raise ValueError(f"{name} is not allowed")


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{text} is not finite")
    return value


# Made once, as json.loads with these arguments would make a new decoder for every row
_JSON_DECODER = json.JSONDecoder(parse_constant=_reject_constant, parse_float=_finite_float)


def decode_json(data, where):
    """
    Return the value encoded by ``encode_json``, raising a FileFormatError naming
    ``where`` if it isn't valid JSON, or has a number that isn't finite (e.g. NaN, or
    1e999), which ``encode_json`` would refuse
    """
    try:
        # Decoded as UTF-8 first, as json.loads would also accept bytes in UTF-16 or UTF-32
        return _JSON_DECODER.decode(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:  # (json.JSONDecodeError is a ValueError)
        raise FileFormatError(f"{where} is not valid: {e}") from e
    except RecursionError:
        raise FileFormatError(f"{where} is not valid: it is nested too deeply") from None


# ---------------------------------------------------------------------------------------
# Tables <-> arrays and attributes (the logical schema)
# ---------------------------------------------------------------------------------------


def _pack(values, dtype):
    """Return (data, offsets) for a ragged column, from a sequence of sequences"""
    offsets = np.zeros(len(values) + 1, dtype=OFFSET_TYPE)
    np.cumsum([len(v) for v in values], out=offsets[1:])
    if dtype == "u1":
        data = np.frombuffer(b"".join(values), dtype="u1")
    else:
        data = np.fromiter((x for v in values for x in v), dtype=dtype, count=int(offsets[-1]))
    return data, offsets


def to_arrays(tables):
    """
    Return the tables as (arrays, attributes): a dict mapping each array's path (e.g.
    "iedges/child") to a 1-D numpy array, and a dict of attributes that can be written
    as JSON. Raises a ValueError if any metadata can't be saved.
    """
    if not isinstance(tables.time_units, str):
        raise ValueError(f"Cannot save time_units {tables.time_units!r}: it must be a str")
    complements = dict(tables.allele_complements)
    _check_json(complements, "allele_complements")
    if not all(isinstance(v, str) for v in complements.values()):
        raise ValueError("Cannot save allele_complements: each complement must be a str")
    encode_json(tables.metadata, "the top-level metadata")  # (so it raises before any file is opened)
    attributes = {
        "format_name": FORMAT_NAME,
        "format_version": list(FORMAT_VERSION),
        "time_units": tables.time_units,
        "allele_complements": complements,
        "metadata": tables.metadata,
    }
    arrays = {}
    for name, columns in COLUMNS.items():
        table = getattr(tables, name)
        for column, dtype in columns.items():
            arrays[f"{name}/{column}"] = np.asarray(getattr(table, column), dtype=dtype)
        item = name[:-1]  # e.g. "node", for error messages
        for column, dtype in RAGGED[name].items():
            values = [row[table._extra_data_cols[column]] for row in table._extra_data]
            if column == "metadata":
                values = [encode_json(v, f"the metadata of {item} {i}") for i, v in enumerate(values)]
            elif column in STRINGS:
                values = [v.encode() for v in values]
            data, offsets = _pack(values, dtype)
            arrays[f"{name}/{column}"] = data
            arrays[f"{name}/{column}_offset"] = offsets
    return arrays, attributes


def _check_attributes(attributes):
    name = attributes.get("format_name")
    if name != FORMAT_NAME:
        raise FileFormatError(f"Not a giglib file (format_name is {name!r}, not {FORMAT_NAME!r})")
    version = attributes.get("format_version")
    # Only ints (not bools), as Python compares e.g. [False, True] and [0.0, 1.0] equal to [0, 1]
    ints = isinstance(version, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in version)
    if not ints or tuple(version) != FORMAT_VERSION:
        expected = ".".join(map(str, FORMAT_VERSION))
        raise FileFormatError(
            f"Cannot load a file of format version {version!r}: this version of giglib only loads format "
            f"version {expected}. The format is experimental, so files can't yet be loaded by versions of "
            "giglib that write a different format version."
        )
    for key, kind in [("time_units", str), ("allele_complements", dict)]:
        if type(attributes.get(key)) is not kind:
            raise FileFormatError(f"The {key} attribute is missing or is not a {kind.__name__}")
    if not all(isinstance(v, str) for v in attributes["allele_complements"].values()):
        raise FileFormatError("Each complement in the allele_complements attribute must be a str")
    if "metadata" not in attributes:
        raise FileFormatError("The metadata attribute is missing")
    try:
        _check_json(attributes["metadata"], "the top-level metadata")
    except ValueError as e:
        raise FileFormatError(f"The metadata attribute is not valid: {e}") from e


def _unpack(data, offsets, path, num_rows):
    """Check a ragged column, and return the values of each row (as numpy arrays)"""
    if len(offsets) != num_rows + 1:
        raise FileFormatError(f"{path}_offset has {len(offsets)} entries, not one more than the {num_rows} rows")
    if offsets[0] != 0 or offsets[-1] != len(data) or np.any(offsets[1:] < offsets[:-1]):
        raise FileFormatError(f"{path}_offset must start at 0, not decrease, and end at the length of {path}")
    bounds = offsets.tolist()
    return [data[start:end] for start, end in zip(bounds[:-1], bounds[1:])]


def from_arrays(arrays, attributes):
    """
    Return Tables made from arrays and (checked) attributes as given by ``to_arrays``,
    checking that the arrays have the expected form (raising a FileFormatError
    otherwise). The indexes are rebuilt, but the tables are not validated.
    """
    from .tables import Tables

    tables = Tables(time_units=attributes["time_units"])
    tables.allele_complements = attributes["allele_complements"]
    tables.metadata = attributes["metadata"]
    for name, columns in COLUMNS.items():
        table = getattr(tables, name)
        if columns:
            lengths = {len(arrays[f"{name}/{column}"]) for column in columns}
        else:
            lengths = {len(arrays[f"{name}/{column}_offset"]) - 1 for column in RAGGED[name]}
            if min(lengths) < 0:
                raise FileFormatError(f"The offsets of the {name} table must have at least one entry")
        if len(lengths) != 1:
            raise FileFormatError(f"The columns of the {name} table have different lengths")
        (num_rows,) = lengths
        rows = np.empty(num_rows, dtype=table._datastore.dtype)
        for column in columns:
            rows[column] = arrays[f"{name}/{column}"]
        extra_data = None
        if RAGGED[name]:
            per_column = []
            for column in RAGGED[name]:
                path = f"{name}/{column}"
                values = _unpack(arrays[path], arrays[f"{path}_offset"], path, num_rows)
                if column == "metadata":
                    values = [decode_json(v.tobytes(), f"{path} of row {i}") for i, v in enumerate(values)]
                elif column in STRINGS:
                    try:
                        values = [v.tobytes().decode() for v in values]
                    except UnicodeDecodeError as e:
                        raise FileFormatError(f"{path} is not valid: {e}") from e
                else:
                    values = [tuple(v.tolist()) for v in values]
                per_column.append(values)
            extra_data = [list(row) for row in zip(*per_column)]
        table._append_rows(rows, extra_data)
    return tables


# ---------------------------------------------------------------------------------------
# The container: Zarr v3
# ---------------------------------------------------------------------------------------


def _zarr():
    try:
        import zarr
    except ImportError as e:
        raise ImportError(
            "Saving and loading GIGs needs the zarr package (version 3 or later), e.g. pip install 'zarr>=3'"
        ) from e
    if int(zarr.__version__.split(".")[0]) < 3:
        raise ImportError(f"Saving and loading GIGs needs zarr version 3 or later, not {zarr.__version__}")
    return zarr


def _open_store(file, mode):
    """A zarr store: the store given, or a zip file at the path given"""
    zarr = _zarr()
    if isinstance(file, str | os.PathLike):
        return zarr.storage.ZipStore(file, mode=mode)
    return file


def dump(tables, file):
    """
    Save tables to ``file``: a path (for a zip file) or a zarr store. A zip file is
    written to a temporary file in the same directory, which then replaces ``file``, so
    that if saving fails, an existing file is unchanged.
    """
    zarr = _zarr()
    # Make all the arrays first, so that if metadata can't be saved, nothing is written
    arrays, attributes = to_arrays(tables)
    if not isinstance(file, str | os.PathLike):
        _write(zarr, file, arrays, attributes)
        return
    temporary = f"{os.fspath(file)}.{uuid.uuid4().hex}.tmp"
    try:
        store = zarr.storage.ZipStore(temporary, mode="w")
        try:
            _write(zarr, store, arrays, attributes)
        finally:
            store.close()
        if os.path.exists(file):
            # Keep the permissions of the file replaced (e.g. so that a private file stays private)
            os.chmod(temporary, stat.S_IMODE(os.stat(file).st_mode))
        os.replace(temporary, file)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def _write(zarr, store, arrays, attributes):
    root = zarr.create_group(store, zarr_format=3, attributes=attributes, overwrite=True)
    for name in COLUMNS:
        group = root.create_group(name)
        for path, data in arrays.items():
            table, column = path.split("/")
            if table != name:
                continue
            array = group.create_array(
                column, shape=data.shape, dtype=data.dtype, chunks=(max(1, min(CHUNK_SIZE, len(data))),)
            )
            if len(data):
                array[:] = data


# The errors that Zarr raises for malformed data, e.g. an invalid zarr.json (a ValueError, or
# for one that isn't a JSON object, a TypeError, or an AttributeError in some versions of Zarr
# 3), or a corrupt chunk (a RuntimeError). Other errors, e.g. of I/O, are not caught
_MALFORMED = (ValueError, TypeError, AttributeError, RuntimeError)


def _read(what, read):
    """
    Return ``read()``, a read from a Zarr store, raising a FileFormatError naming
    ``what`` if it is missing or malformed (but not for other errors, e.g. of I/O)
    """
    try:
        return read()
    except KeyError:
        raise FileFormatError(f"{what} is missing") from None
    except _MALFORMED as e:
        raise FileFormatError(f"{what} is malformed: {e}") from e


def _read_arrays(zarr, root):
    arrays = {}
    for name, columns in COLUMNS.items():
        group = _read(f"The {name} table", lambda name=name: root[name])
        if not isinstance(group, zarr.Group):
            raise FileFormatError(f"The {name} table must be a Zarr group, not an array")
        expected = dict(columns)
        for column, dtype in RAGGED[name].items():
            expected[column] = dtype
            expected[f"{column}_offset"] = OFFSET_TYPE
        for column, dtype in expected.items():
            path = f"{name}/{column}"
            array = _read(f"The array {path}", lambda group=group, column=column: group[column])
            if not isinstance(array, zarr.Array):
                raise FileFormatError(f"{name}/{column} must be a Zarr array, not a group")
            if array.ndim != 1 or array.dtype != np.dtype(dtype):
                raise FileFormatError(
                    f"The array {name}/{column} must be one-dimensional, of type {np.dtype(dtype)}, not "
                    f"{array.ndim}-dimensional, of type {array.dtype}"
                )
            arrays[path] = _read(f"The array {path}", lambda array=array: array[:])
    return arrays


def load(file):
    """Load tables from ``file``: a path (of a zip file) or a zarr store"""
    zarr = _zarr()
    if isinstance(file, str | os.PathLike):
        if not os.path.exists(file):
            raise FileNotFoundError(f"No such file: {os.fspath(file)!r}")
        # Opened (reading its central directory) before making a ZipStore, which can fail
        # to close if it couldn't open the file
        try:
            with zipfile.ZipFile(file):
                pass
        except zipfile.BadZipFile as e:
            raise FileFormatError(f"Not a giglib file (not a zip file): {e}") from e
    store = _open_store(file, "r")
    try:
        try:
            root = zarr.open_group(store, mode="r", zarr_format=3)
        except zipfile.BadZipFile as e:
            raise FileFormatError(f"Not a giglib file (not a zip file): {e}") from e
        except (FileNotFoundError, *_MALFORMED) as e:
            # Zarr's errors for a missing group, or an array rather than a group, are
            # ValueErrors (named differently in different versions of Zarr 3)
            raise FileFormatError(f"Not a giglib file (no Zarr v3 group): {e}") from e
        attributes = dict(root.attrs)
        _check_attributes(attributes)  # first, so that a file of another version gives that error
        return from_arrays(_read_arrays(zarr, root), attributes)
    finally:
        if store is not file:
            store.close()
