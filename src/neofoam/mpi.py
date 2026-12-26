# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""MPI as the first entry of :mod:`neofoam.lifecycle`: started through mpi4py, finalized last.

Every OpenFOAM argList finalizes MPI as it is destroyed, also one MPI was not
initialized by, and a communicator freed after that aborts the process. So MPI
is finalized here, once, after every other teardown (communicators, preCICE),
and the argLists are kept until then.
"""

import sys
import threading
from typing import Any

from neofoam.lifecycle import register

__all__ = ["initialize", "is_initialized", "register_comm"]

_STARTED: list[Any] = []
_STARTING = threading.Lock()


def initialize() -> Any:
    """Initialize MPI through mpi4py and register its finalize; return mpi4py's ``MPI``.

    Call it before anything else touches MPI (an OpenFOAM ``-parallel`` argList,
    a library's communicator), and before registering what needs MPI to end, so
    MPI is finalized last. Repeated calls return the same module; an MPI already
    initialized elsewhere is finalized here too. Thread safe. Raises ``ImportError`` without
    mpi4py (the extra ``neofoam[mpi]``). Example::

        world = initialize().COMM_WORLD
    """
    # the regions of a multiRun build their argLists on threads: a second entry,
    # registered late, would finalize MPI before the earlier ones' teardowns
    with _STARTING:
        if not _STARTED:
            register("MPI", init=_start, teardown=_finalize)
    return _STARTED[0]


def is_initialized() -> bool:
    """Whether MPI is initialized (seen through mpi4py) and not finalized yet.

    Example::

        if is_initialized():
            keep_alive(arguments)
    """
    MPI = sys.modules.get("mpi4py.MPI")
    return MPI is not None and bool(MPI.Is_initialized()) and not MPI.Is_finalized()


def register_comm(name: str, comm: Any) -> None:
    """Free the mpi4py communicator ``comm`` at exit, before MPI is finalized.

    For every communicator a library or solver creates (``Dup``, ``Split``) and
    does not free itself before the process ends. Example::

        register_comm("multiRun region", world.Split(color, key=world.rank))
    """
    MPI = initialize()

    def free() -> None:
        # MPI may have been finalized already, by an argList made before MPI was started
        if comm != MPI.COMM_NULL and not MPI.Is_finalized():
            comm.Free()

    register(name, teardown=free)


def _start() -> None:
    """Initialize MPI (importing mpi4py's ``MPI`` does)."""
    from mpi4py import MPI  # noqa: PLC0415 - the optional extra neofoam[mpi], MPI runs only

    _STARTED.append(MPI)


def _finalize() -> None:
    """Finalize MPI once every process got here."""
    MPI = _STARTED[0]
    if not MPI.Is_finalized():
        MPI.COMM_WORLD.Barrier()
        MPI.Finalize()
