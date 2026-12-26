# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""run_participants runs every region on a thread of its own and raises the first real error."""

from __future__ import annotations

import gc
import signal
import threading
import time
import weakref

import pytest
from framework.coupling.regions import TIMEOUT

from neofoam.framework.coupling import (
    CommChannelClosed,
    CouplingDeadlock,
    InProcessCommChannel,
)
from neofoam.framework.coupling.run import run_participants


def test_run_participants_raises_the_deadlock() -> None:
    comm_channel = InProcessCommChannel()

    with pytest.raises(CouplingDeadlock, match="a waits for 'x' from b"):
        run_participants(
            {
                "a": lambda: comm_channel.receive("b", "a", "x"),
                "b": lambda: comm_channel.receive("a", "b", "y"),
            },
            comm_channel,
        )


def test_run_participants_raises_the_error_before_a_comm_channel_closed_of_another_region() -> None:
    comm_channel = InProcessCommChannel(timeout=TIMEOUT)

    def closed() -> None:
        raise CommChannelClosed("a follows")

    def deadlock() -> None:
        # returns only once a failed: b's error comes second
        with pytest.raises(CommChannelClosed):
            comm_channel.receive("a", "b", "x")
        raise CouplingDeadlock("b deadlocked")

    with pytest.raises(CouplingDeadlock, match="b deadlocked"):
        run_participants({"a": closed, "b": deadlock}, comm_channel)


def test_run_participants_stops_every_region_on_ctrl_c() -> None:
    """Ctrl-C used to leave the regions running: b computes, a waits for it without end."""
    comm_channel = InProcessCommChannel()

    def a() -> None:
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)  # type: ignore[arg-type]
        comm_channel.receive("b", "a", "x")

    def b() -> None:
        time.sleep(0.2)
        comm_channel.receive("a", "b", "x")

    handler = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            run_participants({"a": a, "b": b}, comm_channel)
    finally:
        signal.signal(signal.SIGINT, handler)

    assert not {"a", "b"} & {thread.name for thread in threading.enumerate()}


class _Resource:
    """Stands for a region's argList, whose destructor ends process-wide OpenFOAM state."""


def test_run_participants_keeps_a_failed_region_s_frames_until_every_region_has_left() -> None:
    comm_channel = InProcessCommChannel(timeout=TIMEOUT)
    held: list[weakref.ref[_Resource]] = []
    alive_while_b_runs: list[bool] = []

    def a() -> None:
        resource = _Resource()
        held.append(weakref.ref(resource))
        raise RuntimeError("a failed")

    def b() -> None:
        # returns only once a failed and aborted the comm channel
        with pytest.raises(CommChannelClosed):
            comm_channel.receive("a", "b", "x")
        gc.collect()
        alive_while_b_runs.append(held[0]() is not None)

    with pytest.raises(RuntimeError, match="a failed"):
        run_participants({"a": a, "b": b}, comm_channel)

    assert alive_while_b_runs == [True]
