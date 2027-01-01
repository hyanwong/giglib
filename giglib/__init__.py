import sys
from importlib.metadata import PackageNotFoundError, version

if sys.version_info[0] < 3:  # pragma: no cover
    raise Exception("Python 3 only")

try:
    __version__ = version("giglib")
except PackageNotFoundError:
    __version__ = "unknown version"

from .constants import (
    Const,
    ValidityFlags,  # noqa: F401
)
from .fileformat import FileFormatError  # noqa: F401
from .graph import Descent, Graph, LocalTree  # noqa: F401
from .tables import (
    Homology,  # noqa: F401
    LineageStep,  # noqa: F401
    Locus,  # noqa: F401
    NodePosition,  # noqa: F401
    PositionMap,  # noqa: F401
    Segment,  # noqa: F401
    Tables,
)
from .util import (
    TskitNameWarning,  # noqa: F401
    is_unknown_time,  # noqa: F401
    set_print_options,  # noqa: F401
)

NULL = Const.NULL
NODE_IS_SAMPLE = Const.NODE_IS_SAMPLE
NODE_HAS_RECOMBINATION_RATE = Const.NODE_HAS_RECOMBINATION_RATE
MUTATION_IS_MARK = Const.MUTATION_IS_MARK
UNKNOWN_TIME = Const.UNKNOWN_TIME

_print_options = {"max_lines": 40}


def load(file):
    """
    Load a GIG saved by :meth:`Graph.dump` (experimental: see :ref:`sec_usage_saving`).
    The tables are validated, and the indexes rebuilt, as by :meth:`Tables.graph`.

    :param file: The path of a file written by ``dump()``, or a ``zarr`` store
    :return: The GIG
    :rtype: Graph
    :raises FileFormatError: if the file is not a giglib file, is malformed, or has a
        format version that this version of giglib can't load
    """
    return Tables.load(file).graph()
