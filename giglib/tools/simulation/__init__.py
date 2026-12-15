"""
This package has simple simulators that record their genealogies as GIGs, each in a module
of its own, e.g. :mod:`giglib.tools.simulation.no_recombination`. Code shared by several
simulators, such as the :class:`~giglib.tools.simulation.dtwf.DTWF_simulator` base class for
forward-time simulators, is in modules of its own too.

This package is experimental: see :ref:`sec_tools`. The simulators show how a simulator can
use the tables of a GIG as it runs, e.g. using :meth:`giglib.Tables.find_homology` to
find homologous positions in two parental genomes. Their results are used in the tests.
"""
