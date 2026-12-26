# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""What a NeoFOAM process starts and ends once: each entry's init now, its teardown at exit.

The teardowns run at exit in reverse order of registration, so what started
first ends last (MPI, :mod:`neofoam.mpi`); then what :func:`keep_alive` kept is
released.
"""

import atexit
import gc
from collections.abc import Callable
from typing import Any, Optional

__all__ = ["keep_alive", "register"]

_TEARDOWNS: list[tuple[str, Callable[[], None]]] = []
_KEPT: list[Any] = []


def register(
    name: str,
    init: Optional[Callable[[], None]] = None,
    teardown: Optional[Callable[[], None]] = None,
) -> None:
    """Run ``init`` now, and ``teardown`` as the process exits.

    For a library or solver that starts something once per process and must end
    it in order with the others (MPI, a preCICE participant, a communicator); a
    teardown that needs another entry registers after it. Inits run in order of
    registration, teardowns in reverse order, each once. A failed ``init``
    registers no teardown. Threads may register, in no order of their own. Example::

        register("preCICE A", teardown=participant.finalize)
    """
    if init is not None:
        init()
    if teardown is not None:
        _TEARDOWNS.append((name, teardown))
    _at_exit()


def keep_alive(value: Any) -> None:
    """Keep ``value`` until every teardown has run, then release it.

    For what must outlive the teardowns, such as an OpenFOAM argList, which
    finalizes MPI as it is destroyed (``neofoam.foam.initialization.arg_list``
    keeps its argLists). Example::

        keep_alive(ctx)
    """
    _KEPT.append(value)
    _at_exit()


def _at_exit() -> None:
    """Make :func:`_teardown` the first exit handler of those registered so far."""
    # atexit runs the last registered first: NeoN's Kokkos finalize, registered as
    # NeoN starts, must run after the NeoN objects kept here are released
    atexit.unregister(_teardown)
    atexit.register(_teardown)


def _teardown() -> None:
    """Run the teardowns in reverse order, then release what was kept."""
    while _TEARDOWNS:
        name, teardown = _TEARDOWNS.pop()
        try:
            teardown()
        except BaseException as error:
            error.add_note(f"in the teardown of {name}")
            raise
    _KEPT.clear()
    gc.collect()
