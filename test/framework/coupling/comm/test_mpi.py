# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The MPI comm channel between region roots, and a region's processes (:class:`RegionComm`).

Without MPI the comm channel runs over an in-memory communicator (``FakeComm``, in order per
pair as MPI); under ``mpirun`` ``_helpers.run`` runs each scenario of ``_mpi_scenarios`` on
real processes.
"""

from __future__ import annotations

import threading
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

import numpy as np
import pytest
from _helpers import run
from framework.coupling.comm import _mpi_scenarios as scenarios

from neofoam.framework.coupling import (
    Array,
    CommChannelClosed,
    CoupledPort,
    CouplingDeadlock,
    CouplingLoop,
    CouplingTimeout,
    Exchange,
    FaceData,
    Geometry,
    IdentityMapping,
    IterationState,
    MpiCommChannel,
    Patch,
    RegionComm,
)
from neofoam.framework.coupling.comm.mpi import unique_points
from neofoam.framework.coupling.data import Stream
from neofoam.framework.coupling.exchanges import participant_exchanges
from neofoam.tooling.casebuild import empty

# seconds: a hang guard, never reached by a passing test
HANG = 30.0


class _Request:
    """An ``isend``'s request: complete or never."""

    def __init__(self, completes: bool) -> None:
        self._completes = completes

    def Test(self) -> bool:  # noqa: N802 - mpi4py's name
        return self._completes


class FakeComm:
    """One rank's end of an in-memory communicator; ``completes=False``: no send ever completes."""

    def __init__(
        self, rank: int, boxes: dict[int, deque[Any]], lock: threading.Lock, completes: bool
    ) -> None:
        self.rank = rank
        self._boxes = boxes
        self._lock = lock
        self._completes = completes

    def isend(self, payload: bytes, dest: int, tag: int) -> _Request:
        with self._lock:
            self._boxes[dest].append(payload)
        return _Request(self._completes)

    def iprobe(self, tag: int) -> bool:
        with self._lock:
            return bool(self._boxes[self.rank])

    def recv(self, tag: int) -> bytes:
        with self._lock:
            payload: bytes = self._boxes[self.rank].popleft()
        return payload


def _pair(
    timeout: Optional[float] = HANG, completes: bool = True
) -> tuple[MpiCommChannel, MpiCommChannel]:
    """The comm channels of region ``a`` (rank 0) and ``b`` (rank 1) over one fake communicator."""
    boxes: dict[int, deque[Any]] = {0: deque(), 1: deque()}
    lock = threading.Lock()
    roots = {"a": 0, "b": 1}
    return (
        MpiCommChannel(FakeComm(0, boxes, lock, completes), roots, "a", timeout=timeout),
        MpiCommChannel(FakeComm(1, boxes, lock, completes), roots, "b", timeout=timeout),
    )


def _within(*tasks: Callable[[], None]) -> None:
    """Run ``tasks`` on threads of their own; fail if one hangs, raise the first error."""
    errors: list[BaseException] = []

    def run(task: Callable[[], None]) -> None:
        try:
            task()
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=run, args=(task,), daemon=True) for task in tasks]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=HANG)
    assert not any(thread.is_alive() for thread in threads), "a comm channel call hangs"
    if errors:
        raise errors[0]


def test_mpi_comm_channel_delivers_by_tag_in_the_order_sent() -> None:
    a, b = _pair()
    for i in range(6):
        a.send("a", "b", "odd" if i % 2 else "even", {"i": i, "v": np.full(2, float(i))})

    odd = [b.receive("a", "b", "odd")["i"] for _ in range(3)]
    even = [b.receive("a", "b", "even")["i"] for _ in range(3)]

    assert odd == [1, 3, 5]
    assert even == [0, 2, 4]


def test_mpi_comm_channel_receive_times_out_naming_the_messages_not_received() -> None:
    a, b = _pair(timeout=0.05)
    a.send("a", "b", "extra", 1)
    a.send("a", "b", "extra", 2)

    with pytest.raises(CouplingTimeout) as error:
        b.receive("a", "b", "never")

    message = str(error.value)
    assert "region b waited 0.05 s for 'never' from region a (commChannelTimeout)" in message
    assert "undelivered messages: a→b 'extra' (2)" in message


def test_mpi_comm_channel_refuses_a_message_that_does_not_pickle() -> None:
    a, _b = _pair()

    with pytest.raises(TypeError, match="the message 'f' from region a to region b is not plain"):
        a.send("a", "b", "f", lambda: 1)


def test_mpi_comm_channel_receive_from_a_closed_partner_raises_after_what_it_sent() -> None:
    a, b = _pair(timeout=None)
    seen: list[Any] = []

    def first() -> None:
        a.send("a", "b", "last", "bye")
        a.close("a")

    def second() -> None:
        seen.append(b.receive("a", "b", "last"))
        with pytest.raises(CouplingDeadlock, match="from region a, which finished"):
            b.receive("a", "b", "never")
        b.close("b")

    _within(first, second)

    assert seen == ["bye"]


def test_mpi_comm_channel_receive_from_an_aborted_partner_raises_comm_channel_closed() -> None:
    a, b = _pair(timeout=None)
    a.abort(["a"])

    with pytest.raises(CommChannelClosed, match="which left the coupling"):
        b.receive("a", "b", "never")
    _within(lambda: b.close("b"))


def test_mpi_comm_channel_close_times_out_naming_the_roots_that_did_not_close() -> None:
    a, _b = _pair(timeout=0.05)

    with pytest.raises(CouplingTimeout) as error:
        _within(lambda: a.close("a"))

    message = str(error.value)
    assert "region a waited 0.05 s to close (commChannelTimeout); not closed: b" in message
    assert "sends not complete: none" in message


def test_mpi_comm_channel_close_times_out_naming_the_sends_not_complete() -> None:
    a, b = _pair(timeout=0.05, completes=False)
    a.send("a", "b", "x", 1)
    b.abort(["b"])

    with pytest.raises(CouplingTimeout) as error:
        _within(lambda: a.close("a"))

    assert "not closed: none; sends not complete: a→b 'x', a→b 'closed'" in str(error.value)


def _rank_1() -> FakeComm:
    """Rank 1's end of a fresh fake communicator of two ranks."""
    return FakeComm(1, {0: deque(), 1: deque()}, threading.Lock(), completes=True)


def test_mpi_comm_channel_refuses_a_process_that_is_not_the_region_s_root() -> None:
    with pytest.raises(ValueError, match="only a region's root talks to the other regions"):
        MpiCommChannel(_rank_1(), {"a": 0, "b": 1}, "a")


def test_mpi_comm_channel_refuses_a_negative_timeout() -> None:
    with pytest.raises(ValueError, match="at least 0 seconds"):
        MpiCommChannel(_rank_1(), {"a": 0, "b": 1}, "b", timeout=-1)


class _Flux(FaceData):
    """A heat flux per face."""

    q: Array


def test_region_comm_refuses_identity_for_a_port_spread_over_processes() -> None:
    couplings = participant_exchanges(
        ["a", "b"],
        [Exchange("wall", (("a", "top"), ("b", "bottom")), IdentityMapping())],
        None,
        [CouplingLoop("cht", ("wall",))],
    )
    port = CoupledPort("a", "top", Patch("top"), (Stream(_Flux, print),), ())
    # the refusal comes before any collective: a communicator of two without MPI
    two_processes = RegionComm(SimpleNamespace(rank=0, size=2))

    with pytest.raises(
        ValueError, match=r"'wall' maps a.top by 'identity', but region a runs on 2"
    ):
        two_processes.coupling_op(
            couplings["a"], couplings["a"].loops[0], [port], {"top": Geometry()}, IterationState()
        )


def test_unique_points_tells_shared_points_apart_by_their_coordinates() -> None:
    # two processes' patch points: (1, 0) on both, (2, 0) off by less than the tolerance
    points = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [2.0, 0.0], [2.0 + 1e-13, 0.0]])

    index, unique = unique_points(points)

    assert index.tolist() == [0, 1, 1, 2, 2]
    np.testing.assert_array_equal(unique, [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])


def test_unique_points_keep_the_order_of_points_without_duplicates() -> None:
    index, unique = unique_points(np.array([[3.0], [1.0], [2.0]]))

    assert index.tolist() == [0, 1, 2] and unique[:, 0].tolist() == [3.0, 1.0, 2.0]


def test_unique_points_of_no_points_are_none() -> None:
    index, unique = unique_points(np.empty((0, 3)))

    assert len(index) == 0 and unique.shape == (0, 3)


@pytest.mark.parametrize(
    ("scenario", "processes"),
    [
        (scenarios.order, 2),
        (scenarios.timeout, 2),
        (scenarios.close, 2),
        (scenarios.close_timeout, 2),
        (scenarios.abort, 2),
        (scenarios.pickle, 2),
        (scenarios.refusals, 2),
        (scenarios.region_comm, 5),
        (scenarios.region_comm_refusals, 5),
        (scenarios.ports, 3),
        (scenarios.port_without_points, 3),
        (scenarios.point_ports, 3),
    ],
    ids=lambda value: getattr(value, "__name__", None),
)
def test_mpi_comm_channel_under_mpirun(
    scenario: Callable[[], None], processes: int, tmp_path: Path
) -> None:
    pytest.importorskip("mpi4py", reason="needs mpi4py (the extra neofoam[mpi])")
    case = empty().build_at(tmp_path / "case")

    assert run(case, scenario, np=processes, timeout=120) == [None] * processes
