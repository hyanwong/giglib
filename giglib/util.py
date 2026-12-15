import itertools
import types
import warnings

import numpy as np
import tskit


class TskitNameWarning(UserWarning):
    """
    Warning issued when a name that exists in tskit (but not in giglib) is used
    on a giglib object, e.g. ``gig.num_nodes``. The tskit-like behaviour is
    provided, but the warning suggests the giglib equivalent.
    """


def warn_tskit_name(name, suggestion, *, obj="gig", tskit_obj="ts"):
    """
    Warn that ``<obj>.<name>`` does not exist in giglib, and suggest the giglib
    equivalent of the tskit ``<tskit_obj>.<name>``. By default, ``obj`` is a
    :class:`Graph` (``gig``), the equivalent of a tskit ``TreeSequence`` (``ts``).
    """
    warnings.warn(
        f"{obj}.{name} does not exist in giglib: for the equivalent of tskit's {tskit_obj}.{name}, try {suggestion}",
        TskitNameWarning,
        stacklevel=3,
    )


def is_unknown_time(time):
    """
    Test whether a time (or an array of times) is :data:`~giglib.UNKNOWN_TIME`. This is
    needed because ``UNKNOWN_TIME`` is a NaN value, so ``time == UNKNOWN_TIME`` is
    always False.

    :param time: A single time, or an array of times
    :return: A boolean (or an array of booleans)
    """
    return tskit.is_unknown_time(time)


def _iupac_complements():
    pairs = {"A": "T", "C": "G", "R": "Y", "K": "M", "S": "S", "W": "W", "B": "V", "D": "H", "N": "N"}
    complements = {}
    for a, b in pairs.items():
        for x, y in ((a, b), (a.lower(), b.lower())):
            complements[x] = y
            complements[y] = x
    complements["-"] = "-"
    return complements


#: The default map of allele complements, containing the IUPAC nucleotide codes
#: (in upper and lower case) and ``"-"`` (which maps to itself)
DEFAULT_ALLELE_COMPLEMENTS = types.MappingProxyType(_iupac_complements())


def complement_allele(allele, complements):
    """
    Return the allele that would be read on the opposite strand, using a map of
    complements (see :ref:`sec_design_mutations_strands`):

    1. If ``allele`` is a key in ``complements``, return the corresponding value.
    2. Otherwise, if ``allele`` has more than one character, and every character is
       in ``complements``, return its reverse complement.
    3. Otherwise, return ``allele`` unchanged (it is treated as strand-symmetric).

    :param str allele: The allele to complement
    :param dict complements: The map of complements
    :rtype: str
    """
    if allele in complements:
        return complements[allele]
    if len(allele) > 1 and all(c in complements for c in allele):
        return "".join(complements[c] for c in reversed(allele))
    return allele


def as_id(x):
    """
    Convert a single item to an integer ID. ``x`` can either be an integer,
    or an object with an integer ``.id`` attribute (e.g. a :class:`~giglib.graph.Node`).
    """
    if isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)):
        return x
    try:
        x_id = x.id
    except AttributeError:
        raise TypeError(f"Expected an integer ID or an object with an .id attribute, not {x!r}") from None
    return as_id(x_id)


def as_ids(x):
    """
    Convert a collection of items to a numpy array of integer IDs. ``x`` can be
    an array of IDs, a view of objects returned by a :class:`~giglib.Graph` method
    (which has an ``.ids`` attribute), or any iterable of integers or of objects
    with an ``.id`` attribute.
    """
    if hasattr(x, "ids") and not hasattr(x, "id"):
        return x.ids
    if isinstance(x, np.ndarray) and np.issubdtype(x.dtype, np.integer):
        return x
    return np.array([as_id(i) for i in x], dtype=np.int64)


def truncate_rows(num_rows, limit=None):
    """
    Return a list of indexes into a set of rows, but if a ``limit`` is set, truncate the
    number of rows and place a single ``-1`` entry, instead of the intermediate indexes
    """
    if limit is None or num_rows <= limit:
        return range(num_rows)
    return itertools.chain(
        range(limit // 2),
        [-1],
        range(num_rows - (limit - (limit // 2)), num_rows),
    )


def set_print_options(*, max_lines=40):
    """
    Set the options for printing to strings and HTML

    :param integer max_lines: The maximum number of lines to print from a table, beyond
    this number the middle of the table will be skipped.
    """
    # avoid circular import complaints
    from . import _print_options  # pylint: disable=import-outside-toplevel

    _print_options["max_lines"] = max_lines


def decode_tskit_metadata(value, schema):
    """
    Return the metadata of a row of a _tskit_ table (decoded by the table's schema) as
    giglib metadata: as it is, except that empty metadata in a table without a schema
    (``b""``, which is what _tskit_ stores for a row without metadata) becomes ``None``,
    as in giglib. (:func:`encode_tskit_metadata` writes ``None`` as ``b""``, so this
    reverses it.)

    :param value: The metadata, as decoded by the schema
    :param tskit.MetadataSchema schema: The metadata schema of the table
    """
    if schema.schema is None and value == b"":
        return None
    return value


def encode_tskit_metadata(values, name):
    """
    Return the metadata schema and the values encoded as bytes, for writing metadata
    to a tskit table, or to the top-level metadata (a single value). _giglib_'s
    metadata can be any Python object, but _tskit_ stores bytes, with one schema for
    each table, so: if every value is ``None`` or bytes, they are written as they are
    (``None`` as ``b""``), with no schema; otherwise, they are written as JSON (``None``
    as JSON ``null``), with _tskit_'s permissive JSON schema.

    :param list values: The metadata of each row (in order)
    :param str name: What the metadata belongs to, for error messages (e.g. "node")
    :raises ValueError: if the values can't all be written in the same way
    """
    if all(value is None or isinstance(value, bytes) for value in values):
        return tskit.MetadataSchema(None), [b"" if value is None else value for value in values]
    schema = tskit.MetadataSchema.permissive_json()
    encoded = []
    for i, value in enumerate(values):
        if isinstance(value, bytes):
            raise ValueError(
                f"Cannot write {name} metadata to tskit: row {i} is bytes, but other rows aren't, "
                "and a tskit table has one schema for all its rows"
            )
        try:
            encoded.append(schema.validate_and_encode_row(value))
        except tskit.MetadataEncodingError as e:
            raise ValueError(f"Cannot write {name} metadata to tskit: row {i} can't be written as JSON ({e})") from e
    return schema, encoded
