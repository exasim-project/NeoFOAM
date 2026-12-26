# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The regions of a coupled case run, each on a thread of its own: :func:`run_participants`."""

from __future__ import annotations

import contextvars
import threading
from typing import Callable, Mapping, TypeVar

from .comm.channel import CommChannel, CommChannelClosed

T = TypeVar("T")


def run_participants(
    tasks: Mapping[str, Callable[[], T]], comm_channel: CommChannel
) -> dict[str, T]:
    """Run every region's task on its own thread; each task's result, by region.

    The threads report to the calling thread's execution observer. A failing
    region aborts the comm channel for all, so none waits forever; then the first
    error that is not a :class:`CommChannelClosed` (a consequence) is raised. Each
    error keeps the frames of its region's run, and each result its context, until
    every region has left: an OpenFOAM argList among them must not be destroyed
    (which ends process-wide OpenFOAM state) while other regions run.
    Ctrl-C aborts the comm channel too and raises ``KeyboardInterrupt`` once the
    regions have left.
    Each task runs its region's solver, typically ``SolverRuntime.run``.

    Example::

        comm_channel = InProcessCommChannel()
        by_region = participant_exchanges(["solid", "fluid"], exchanges, comm_channel, loops)
        tasks = {
            region: solver.instantiate(region=region, coupling=coupling).run
            for region, coupling in by_region.items()
        }
        contexts = run_participants(tasks, comm_channel)
    """
    results: dict[str, T] = {}
    errors: list[BaseException] = []
    lock = threading.Lock()

    def run(region: str, task: Callable[[], T]) -> None:
        try:
            results[region] = task()
        except BaseException as error:  # re-raised in the calling thread; holds its frames
            with lock:
                errors.append(error)
            comm_channel.abort(tasks)
        finally:
            comm_channel.close(region)

    threads = [
        threading.Thread(
            target=contextvars.copy_context().run, args=(run, region, task), name=region
        )
        for region, task in tasks.items()
    ]
    comm_channel.start(tasks)
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    except KeyboardInterrupt:
        # each region leaves at its next receive; a second Ctrl-C leaves at once
        comm_channel.abort(tasks)
        for thread in threads:
            if thread.ident is not None:
                thread.join()
        raise
    if errors:
        raise next((e for e in errors if not isinstance(e, CommChannelClosed)), errors[0])
    return {region: results[region] for region in tasks}
