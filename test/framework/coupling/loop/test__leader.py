# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The Leader on hand-made streams: convergence, relaxation, final iteration, residuals."""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pytest
from framework.coupling.regions import never

from neofoam.framework.coupling import (
    CouplingAcceleration,
    CouplingConvergence,
    CouplingLoop,
    CouplingNotConvergedWarning,
    RelativeConvergence,
    StreamChange,
)
from neofoam.framework.coupling.comm.channel import Data
from neofoam.framework.coupling.loop._leader import CouplingOutcome, GroupStream, Leader


def test_a_residual_is_the_largest_relative_change_of_its_data_field() -> None:
    """``U`` goes to zero: its residual is the absolute change."""
    streams = [
        GroupStream("a", "p", "T", ("T",), ("b", "p"), "x"),
        GroupStream("b", "p", "T", ("T",), ("a", "p"), "x"),
        GroupStream("a", "q", "q", ("q",), ("b", "q"), "y"),
        GroupStream("b", "q", "U", ("U",), ("a", "q"), "y"),
    ]
    leader = Leader(streams, "b.n", CouplingLoop("n", ("x", "y"), convergence=(never,)), ("a", "b"))
    leader.decide(
        {
            ("a", "p", "T"): {"T": np.array([1.0, 0.0])},
            ("b", "p", "T"): {"T": np.array([1.0])},
            ("a", "q", "q"): {"q": np.array([0.0])},
            ("b", "q", "U"): {"U": np.array([1.0])},
        },
        0,
    )

    leader.decide(
        {
            ("a", "p", "T"): {"T": np.array([2.0, 0.0])},
            ("b", "p", "T"): {"T": np.array([1.0])},
            ("a", "q", "q"): {"q": np.array([0.0])},
            ("b", "q", "U"): {"U": np.array([0.0])},
        },
        1,
    )

    assert leader.residuals == {"T": 0.5, "q": 0.0, "U": 1.0}


def _group() -> list[GroupStream]:
    return [
        GroupStream("a", "p", "x", ("x",), ("b", "p"), "a-b"),
        GroupStream("b", "p", "x", ("x",), ("a", "p"), "a-b"),
    ]


def test_a_convergence_on_a_field_no_port_sends_raises_as_the_leader_is_built() -> None:
    with pytest.raises(
        ValueError,
        match=r"coupling b.coupling: convergence RelativeConvergence on T, which no port of the "
        r"loop sends \(they send \['x'\]\)",
    ):
        Leader(
            _group(),
            "b.coupling",
            CouplingLoop(
                "coupling", ("a-b",), convergence=(RelativeConvergence(data="T", limit=1e-5),)
            ),
            ("a", "b"),
        )


def test_a_field_reports_an_infinite_residual_until_an_iteration_measured_it() -> None:
    leader = Leader(
        _group(), "b.coupling", CouplingLoop("coupling", ("a-b",), convergence=(never,)), ("a", "b")
    )
    assert leader.residuals == {"x": math.inf}

    # the first decision starts the first iteration: nothing measured yet
    leader.decide({("a", "p", "x"): {"x": np.ones(1)}, ("b", "p", "x"): {"x": np.ones(1)}}, 0)
    assert leader.residuals == {"x": math.inf}

    leader.decide({("a", "p", "x"): {"x": np.ones(1)}, ("b", "p", "x"): {"x": np.full(1, 2.0)}}, 1)
    assert leader.residuals == {"x": 0.5}


def _streams() -> list[GroupStream]:
    """Two exchanges x and y between a and b."""
    return [
        GroupStream("a", "p", "v", ("v",), ("b", "p"), "x"),
        GroupStream("b", "p", "v", ("v",), ("a", "p"), "x"),
        GroupStream("a", "q", "v", ("v",), ("b", "q"), "y"),
        GroupStream("b", "q", "v", ("v",), ("a", "q"), "y"),
    ]


def _data(*values: float) -> dict[tuple[str, str, str], dict[str, Any]]:
    """The data of the streams of :func:`_streams`, in their order."""
    return {stream.id: {"v": np.array([value])} for stream, value in zip(_streams(), values)}


def test_an_acceleration_relaxes_only_the_streams_of_its_exchange() -> None:
    relaxed: list[list[float]] = []

    def halve(sent: list[dict[str, Any]], iteration: int) -> list[dict[str, Any]]:
        relaxed.append([float(data["v"][0]) for data in sent])
        return [{"v": data["v"] / 2} for data in sent]

    loop = CouplingLoop("n", ("x", "y"), scheme="parallel", acceleration={"x": halve})
    leader = Leader(_streams(), "b.n", loop, ("a", "b"))

    carried = leader.decide(_data(1.0, 2.0, 10.0, 20.0), 0)

    assert carried is not None
    assert relaxed == [[1.0, 2.0]]
    assert [float(data["v"][0]) for data in carried.values()] == [0.5, 1.0, 10.0, 20.0]


def test_a_loop_converges_once_every_measure_of_its_convergence_holds() -> None:
    verdicts = {"first": True, "second": False}

    class _Verdict(CouplingConvergence):
        name: str

        def __call__(self, changes: list[StreamChange]) -> bool:
            return verdicts[self.name]

    loop = CouplingLoop(
        "n", ("x", "y"), convergence=(_Verdict(name="first"), _Verdict(name="second"))
    )
    leader = Leader(_streams(), "b.n", loop, ("a", "b"))
    assert leader.decide(_data(1.0, 2.0, 3.0, 4.0), 0) is not None
    assert leader.decide(_data(1.0, 2.0, 3.0, 4.0), 1) is not None

    verdicts["second"] = True

    assert leader.decide(_data(1.0, 2.0, 3.0, 4.0), 2) is not None
    assert leader.final
    assert leader.decide(_data(1.0, 2.0, 3.0, 4.0), 3) is None
    assert leader.outcome is not None and leader.outcome.converged


def test_every_measure_of_a_loop_sees_every_iteration() -> None:
    class _Counting(CouplingConvergence):
        calls: list[int] = []

        def __call__(self, changes: list[StreamChange]) -> bool:
            self.calls.append(len(self.calls))
            return True

    # listed after a measure that does not hold: a residual-relative one keeps its first
    counting = _Counting()
    loop = CouplingLoop("n", ("x", "y"), convergence=(never, counting))
    leader = Leader(_streams(), "b.n", loop, ("a", "b"))
    for iteration in range(3):
        leader.decide(_data(1.0, 2.0, 3.0, 4.0), iteration)

    assert counting.calls == [0, 1]


def test_a_loop_without_convergence_converges_once_the_data_is_unchanged() -> None:
    leader = Leader(_streams(), "b.n", CouplingLoop("n", ("x", "y")), ("a", "b"))

    assert leader.decide(_data(1.0, 2.0, 3.0, 4.0), 0) is not None
    assert leader.decide(_data(1.0, 2.0, 3.0, 5.0), 1) is not None
    assert leader.decide(_data(1.0, 2.0, 3.0, 5.0), 2) is not None
    assert leader.final
    assert leader.decide(_data(1.0, 2.0, 3.0, 5.0), 3) is None


def test_the_leader_tells_which_iteration_is_final() -> None:
    loop = CouplingLoop("coupling", ("a-b",), convergence=(never,), max_iterations=2)
    leader = Leader([], "c.coupling", loop, ("c",))

    assert leader.decide({}, 0) == {} and not leader.final
    assert leader.decide({}, 1) == {} and leader.final
    with pytest.warns(CouplingNotConvergedWarning) as warned:
        assert leader.decide({}, 2) is None
    # the warning points at the caller outside the framework
    assert warned[0].filename == __file__
    assert not leader.final


def test_explicit_coupling_runs_one_iteration_without_a_not_converged_warning() -> None:
    loop = CouplingLoop("coupling", ("a-b",), convergence=(never,), max_iterations=1)
    leader = Leader(_group(), "b.coupling", loop, ("a", "b"))
    data = {("a", "p", "x"): {"x": np.ones(1)}, ("b", "p", "x"): {"x": np.ones(1)}}

    assert leader.decide(data, 0) is not None and leader.final
    with warnings.catch_warnings():
        warnings.simplefilter("error", CouplingNotConvergedWarning)
        assert leader.decide(data, 1) is None

    assert leader.outcome is not None and leader.outcome.iterations == 1


def test_a_stream_is_received_fresh_when_its_sender_steps_earlier_in_a_serial_loop() -> None:
    """``b`` only receives (it sends nothing): its rank comes from the loop's group."""
    streams = [GroupStream("a", "p", "x", ("x",), ("b", "p"), "a-b")]

    leader = Leader(streams, "b.n", CouplingLoop("n", ("a-b",)), ("a", "b"))

    assert leader.fresh(("a", "p", "x"))


def test_the_leader_keeps_the_outcome_of_the_last_time_step_only() -> None:
    loop = CouplingLoop("coupling", ("a-b",), max_iterations=1)
    leader = Leader(_group(), "b.coupling", loop, ("a", "b"))
    for value in (1.0, 3.0):
        data = {("a", "p", "x"): {"x": np.ones(1)}, ("b", "p", "x"): {"x": np.full(1, value)}}
        leader.decide(data, 0)
        leader.decide({**data, ("b", "p", "x"): {"x": np.full(1, value + 1.0)}}, 1)

    # b's x went 3 -> 4 in the second time step (1 -> 2 in the first); observers get both
    assert leader.outcome == CouplingOutcome(iterations=1, converged=False, residuals={"x": 0.25})
    assert not hasattr(leader, "outcomes")


def test_the_leader_hands_an_acceleration_the_final_iterations_data() -> None:
    class _Recording(CouplingAcceleration):
        iterations: list[int] = []
        closed: list[list[float]] = []

        def __call__(self, sent: list[Data], iteration: int) -> list[Data]:
            self.iterations.append(iteration)
            return sent

        def converged(self, sent: list[Data]) -> None:
            self.closed.append([float(data["v"][0]) for data in sent])

    recording = _Recording()
    loop = CouplingLoop("n", ("x", "y"), scheme="parallel", acceleration={"x": recording})
    leader = Leader(_streams(), "b.n", loop, ("a", "b"))
    # converged in iteration 2: the third is final
    for iteration, values in enumerate([(1.0, 2.0, 3.0, 4.0), *[(5.0, 6.0, 7.0, 8.0)] * 2]):
        leader.decide(_data(*values), iteration)
    assert leader.final and recording.closed == []

    assert leader.decide(_data(9.0, 6.0, 7.0, 8.0), 3) is None

    # what exchange x's streams sent in the final iteration, once, after its last relaxation
    assert recording.iterations == [1, 2, 3]
    assert recording.closed == [[9.0, 6.0]]


def test_the_leader_starts_a_new_series_of_every_measure_each_time_step() -> None:
    class _Counting(CouplingConvergence):
        series: list[int] = []

        def __call__(self, changes: list[StreamChange]) -> bool:
            return True

        def new_series(self) -> None:
            self.series.append(len(self.series))

    counting = _Counting()
    leader = Leader(
        _streams(), "b.n", CouplingLoop("n", ("x", "y"), convergence=(counting,)), ("a", "b")
    )
    for _time_step in range(2):
        for iteration in range(3):
            leader.decide(_data(1.0, 2.0, 3.0, 4.0), iteration)

    assert counting.series == [0, 1]
