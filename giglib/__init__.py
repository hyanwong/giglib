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
    ValidFlags,  # noqa: F401
)
from .graph import Graph  # noqa: F401
from .tables import (
    Homology,  # noqa: F401
    LineageStep,  # noqa: F401
    Position,  # noqa: F401
    PositionMap,  # noqa: F401
    Segment,  # noqa: F401
    Tables,  # noqa: F401
)
from .util import (
    TskitNameWarning,  # noqa: F401
    is_unknown_time,  # noqa: F401
    set_print_options,  # noqa: F401
)

NULL = Const.NULL
NODE_IS_SAMPLE = Const.NODE_IS_SAMPLE
UNKNOWN_TIME = Const.UNKNOWN_TIME

_print_options = {"max_lines": 40}
