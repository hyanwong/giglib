"""
Provenance records, which say how a set of tables was made (see :ref:`sec_usage_provenance`).
A record is a JSON string, following _tskit_'s provenance schema, so that records can be copied
between GIGs and tree sequences unchanged.
"""

import datetime
import json
import math
import platform
import warnings

import numpy as np
import tskit

#: The version of _tskit_'s provenance schema that the records follow
SCHEMA_VERSION = "1.0.0"


def timestamp():
    """The current time, as an ISO 8601 string (in UTC), for a provenance record"""
    return datetime.datetime.now(datetime.UTC).isoformat()


def environment():
    """The computing environment, as recorded in each provenance record"""
    return {
        # The name of the computer (platform.node()) is left out, as it can identify a person
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
        },
        "python": {"implementation": platform.python_implementation(), "version": platform.python_version()},
        "libraries": {"numpy": {"version": np.__version__}, "tskit": {"version": tskit.__version__}},
    }


def jsonable(value):
    """
    Return a copy of ``value`` made of what JSON can hold, as it is recorded by
    :func:`make_record`: dicts (with str keys), lists, and Python strings, finite numbers,
    bools and None. Numpy numbers and arrays become Python numbers and lists, tuples become
    lists, dict keys become strings (as JSON would make a number), infinite and NaN numbers
    become the strings ``"inf"``, ``"-inf"`` and ``"nan"``, and functions are recorded by
    name. Anything else (e.g. a generator, or an object of a class of one's own) is recorded by
    its ``repr()``, with a warning: provenance records what it can, rather than everything.
    """
    if isinstance(value, np.generic | np.ndarray):
        value = value.tolist()
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, dict):
        return {_jsonable_key(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [jsonable(item) for item in value]
    if callable(value) and hasattr(value, "__qualname__"):
        return f"{value.__module__}.{value.__qualname__}"
    warnings.warn(
        f"A value of type {type(value).__name__} can't be recorded exactly in provenance, so is recorded "
        "by its repr()",
        stacklevel=2,
    )
    return repr(value)


def _jsonable_key(key):
    key = jsonable(key)
    return key if isinstance(key, str) else json.dumps(key)


def make_record(parameters):
    """
    Return a provenance record (a JSON string) of an operation of giglib, with the given
    ``parameters``: a dict whose ``"command"`` names the operation (e.g. ``"simplify"``). As
    in _tskit_, the record also has the ``schema_version``, the ``software`` (giglib and its
    version) and the ``environment``. The parameters are recorded as :func:`jsonable` gives
    them.

    :param dict parameters: The parameters of the operation
    :return: A record for :meth:`~giglib.tables.ProvenanceTable.add_row`
    :rtype: str
    """
    from . import __version__  # (imported here, as giglib imports this module)

    record = {
        "schema_version": SCHEMA_VERSION,
        "software": {"name": "giglib", "version": __version__},
        "parameters": jsonable(parameters),
        "environment": environment(),
    }
    return json.dumps(record, allow_nan=False)
