# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Ending a parallel run when one of its ranks raises."""

import sys
from types import TracebackType
from typing import Optional

from pybFoam import Pstream

from neofoam import neofoam_bindings as nfb

_installed = False


def abort_parallel_run_on_uncaught_error() -> None:
    """Make an uncaught exception on any rank end the whole MPI job with a non-zero exit.

    Call it once at the start of a solver's ``run``; repeated calls are no-ops. The
    traceback is printed as before, then, under ``-parallel``, ``MPI_Abort`` ends every
    rank. Without it the rank that raised reaches ``MPI_Finalize`` in ``~argList`` while
    the others wait in their next collective, and the job hangs. A serial run, and a
    caller that catches the exception, are not affected. Example::

        abort_parallel_run_on_uncaught_error()
        solver = incompressibleFluidNeoN.instantiate(argv=argv)
    """
    global _installed
    if _installed:
        return
    previous_hook = sys.excepthook

    def hook(
        exc_type: type[BaseException],
        exc: BaseException,
        traceback: Optional[TracebackType],
    ) -> None:
        previous_hook(exc_type, exc, traceback)
        if Pstream.parRun():
            sys.stdout.flush()
            sys.stderr.flush()
            nfb.abort_parallel_run()

    sys.excepthook = hook
    _installed = True
