# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleVoFNeoN restarted from a write time continues the run it was written by.

``DAM_BREAK`` (the tutorial meshed and set, ``sigma 0``, fixed ``deltaT 1e-3``, Serial)
runs to ``t = 0.02`` in one go, and to ``t = 0.01`` followed by a restart from that
directory (``startFrom startTime`` or ``latestTime``) to ``t = 0.02``. ``writeFormat
binary`` writes the doubles exactly, so the restart reads the state the first run left. interFoam
writes ``phi`` and its restart reads it (createPhi.H); without it the restart rebuilds ``phi``
as ``flux(U)``, which differs from the projected flux, and the two runs part far above
round-off (alpha.water by up to 0.01 at ``t = 0.02``, measured).

On Serial the steps are the same operations on the same doubles, so the fields agree to
round-off.
"""

import re

import numpy as np
import pytest
from _helpers import Run, run_solver
from _templates.control import run_for

from neofoam.tooling.casebuild import Pipeline, patch

from .dam_break import DAM_BREAK, DIAGONAL_ALPHA, DIAGONAL_P_RGH, sigma

_FIELDS = ["alpha.water", "p_rgh", "U"]
_RTOL = 1e-12


def _dam_break(end_time: float) -> Pipeline:
    # test_damBreak_comparison's matrix solvers: NeoN's Ic for DIC fails on this matrix.
    return (
        DAM_BREAK
        | run_for(end_time, 0.01, writeFormat="binary")
        | patch("system/controlDict", adjustTimeStep=False, deltaT=1e-3, executor="Serial")
        | sigma(0)
        | DIAGONAL_P_RGH
        | DIAGONAL_ALPHA
    )


# The controlDict entries that start the second run from 0.01.
_RESTART: dict[str, dict[str, object]] = {
    "startTime": {"startFrom": "startTime", "startTime": 0.01},
    "latestTime": {"startFrom": "latestTime"},
}


@pytest.fixture(scope="module")
def continuous(tmp_path_factory: pytest.TempPathFactory) -> Run:
    case = _dam_break(0.02).build_at(tmp_path_factory.mktemp("continuous") / "case")
    return run_solver("incompressibleVoFNeoN", case)


@pytest.fixture(scope="module")
def first(tmp_path_factory: pytest.TempPathFactory) -> Run:
    """The run to 0.01, where the restarts begin."""
    case = _dam_break(0.01).build_at(tmp_path_factory.mktemp("first") / "case")
    return run_solver("incompressibleVoFNeoN", case)


@pytest.fixture(scope="module", params=list(_RESTART))
def restarted(
    request: pytest.FixtureRequest, first: Run, tmp_path_factory: pytest.TempPathFactory
) -> Run:
    restart = patch("system/controlDict", endTime=0.02, **_RESTART[request.param])
    case = (first.case | restart).build_at(tmp_path_factory.mktemp("restart") / "case")
    run = run_solver("incompressibleVoFNeoN", case)
    # Run reads a field from a staged 0/, which a startTime of 0.01 does not find.
    patch("system/controlDict", startTime=0)(run.case)
    return run


def test_the_first_run_writes_phi(first: Run) -> None:
    assert (first.case.path / "0.01" / "phi").is_file()


@pytest.mark.parametrize(
    "restarted",
    [
        "startTime",
        pytest.param(
            "latestTime",
            marks=pytest.mark.xfail(
                strict=True,
                reason="the solution loop counts from startTime, not from Foam::Time's start: "
                "20 steps to t = 0.03",
            ),
        ),
    ],
    indirect=True,
)
def test_the_restart_runs_only_the_steps_after_the_write_time(restarted: Run) -> None:
    """The case keeps its ``0/``, and a rerun from there would reach the same fields."""
    times = [float(time) for time in re.findall(r"^Time = (\S+)$", restarted.stdout, re.M)]

    assert len(times) == 10
    assert times[0] >= 0.01


def test_the_restart_reproduces_the_continuous_run(continuous: Run, restarted: Run) -> None:
    for name in _FIELDS:
        expected = getattr(continuous.at(0.02), name)
        np.testing.assert_allclose(
            getattr(restarted.at(0.02), name),
            expected,
            rtol=_RTOL,
            atol=_RTOL * float(np.abs(expected).max()),
            err_msg=f"damBreak restarted at 0.01, {name} at 0.02",
        )
