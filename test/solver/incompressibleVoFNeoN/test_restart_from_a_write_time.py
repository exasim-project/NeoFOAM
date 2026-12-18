# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleVoFNeoN restarted from a write time continues the run it was written by.

``DAM_BREAK`` (the tutorial meshed and set, ``sigma 0``, fixed ``deltaT 1e-3``, Serial)
runs to ``t = 0.02`` in one go, and to ``t = 0.01`` followed by a restart from that
directory (``startFrom latestTime``) to ``t = 0.02``. ``writeFormat binary`` writes the
doubles exactly, so the restart reads the state the first run left. interFoam writes
``phi`` and its restart reads it (createPhi.H); without it the restart rebuilds ``phi``
as ``flux(U)``, which differs from the projected flux, and the two runs part far above
round-off (alpha.water by up to 0.01 at ``t = 0.02``, measured).

Each run is a NeoN process (one Kokkos runtime each). On Serial the steps are the same
operations on the same doubles, so the fields agree to round-off (``_RTOL``, 1e-12 for a
sum over 3,000 cells).
"""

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


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Run, Run, Run]:
    """The continuous run to 0.02, the first run to 0.01 and its restart to 0.02."""
    work_dir = tmp_path_factory.mktemp("restart")
    continuous = run_solver(
        "incompressibleVoFNeoN", _dam_break(0.02).build_at(work_dir / "continuous")
    )
    first = run_solver("incompressibleVoFNeoN", _dam_break(0.01).build_at(work_dir / "first"))
    restart_case = (
        first.case | patch("system/controlDict", startFrom="latestTime", endTime=0.02)
    ).build_at(work_dir / "restart")
    restarted = run_solver("incompressibleVoFNeoN", restart_case)
    return continuous, first, restarted


def test_the_first_run_writes_phi(runs: tuple[Run, Run, Run]) -> None:
    _, first, _ = runs

    assert (first.case.path / "0.01" / "phi").is_file()


def test_the_restart_reproduces_the_continuous_run(runs: tuple[Run, Run, Run]) -> None:
    continuous, _, restarted = runs

    for name in _FIELDS:
        expected = getattr(continuous.at(0.02), name)
        np.testing.assert_allclose(
            getattr(restarted.at(0.02), name),
            expected,
            rtol=_RTOL,
            atol=_RTOL * float(np.abs(expected).max()),
            err_msg=f"damBreak restarted at 0.01, {name} at 0.02",
        )
