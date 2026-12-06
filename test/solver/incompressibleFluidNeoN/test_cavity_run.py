# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""End-to-end cavity run test for ``incompressibleFluidNeoN`` and ``incompressibleFluid``.

Builds the lid-driven-cavity case (``CASES["setup_pimple"]``) with the ``casebuild``
pipeline — short-transient ``controlDict`` timings + ``blockMesh`` — then runs the
solver in an isolated subprocess (NeoN/Kokkos keep per-process
global state that does not survive a second in-process run), and asserts the run
completed with finite ``p`` / ``U`` output fields.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from _cases.cpp import CASES
from _compare import assert_close
from _helpers import Run, run
from _solver_cases import solve_fluid_case, solve_neon_case

from neofoam.tooling.casebuild import block_mesh, patch

SOLVERS = (
    pytest.param(solve_fluid_case, id="incompressibleFluid"),
    pytest.param(solve_neon_case, id="incompressibleFluidNeoN"),
)

# Short transient: fixed steps (deltaT 0.005) over 100 steps exercises the full
# outer-PIMPLE / inner-PISO machinery while staying fast.
END_TIME = 0.5
N_STEPS = 100  # END_TIME / deltaT


@pytest.mark.parametrize("solver", SOLVERS)
def test_cavity_runs_to_finite_fields(tmp_path: Path, solver: Callable[[], Run]) -> None:
    """The solver completes the cavity case with finite fields."""
    case = (
        CASES["setup_pimple"]
        | patch("system/controlDict", endTime=END_TIME, writeInterval=N_STEPS)
        | block_mesh()
    ).build_at(tmp_path / "cavity")

    result = run(case, solver)

    assert "End" in result.log()
    assert result.time == END_TIME
    assert np.all(np.isfinite(result.p)), "p contains non-finite values"
    assert np.all(np.isfinite(result.U)), "U contains non-finite values"
    assert float(np.max(np.abs(result.U))) > 0.0, "U stayed identically zero"


# Restart: two write steps of deltaT 0.005 per run, so the uninterrupted run writes
# 0.01 and 0.02, and the restart from 0.01 must write 0.02 alone.
RESTART_DELTA_T = 0.005
RESTART_WRITE_STEPS = 2
RESTART_TIME = 0.01
RESTART_END_TIME = 0.02


@pytest.mark.parametrize(
    ("solver", "peak_fraction"),
    [
        # phi is written, so the restart reads the state the uninterrupted run
        # holds in memory (writePrecision 15).
        pytest.param(solve_fluid_case, 1e-12, id="incompressibleFluid"),
        # NeoN writes no phi; the restart's flux is fvc::flux(U), not the corrected
        # flux. That alone moves p by 2.7e-4 and U by 2.5e-4 of their peaks
        # (incompressibleFluid with 0.01/phi deleted: the same 2.6e-4 / 2.3e-4).
        pytest.param(solve_neon_case, 5e-4, id="incompressibleFluidNeoN"),
    ],
)
def test_cavity_restart_continues_from_the_latest_time(
    tmp_path: Path, solver: Callable[[], Run], peak_fraction: float
) -> None:
    """A ``startFrom latestTime`` run continues the clock and matches an uninterrupted run.

    Before the fix the loop restarted at the controlDict's ``startTime 0`` while
    ``Foam::Time`` continued from 0.01, so the restart wrote ``0.02`` and ``0.03``.
    """
    base = (
        CASES["setup_pimple"]
        | patch(
            "system/controlDict",
            deltaT=RESTART_DELTA_T,
            endTime=RESTART_END_TIME,
            writeInterval=RESTART_WRITE_STEPS,
        )
        | block_mesh()
    ).build_at(tmp_path / "base")
    uninterrupted = run(base, solver)
    first_half = (base | patch("system/controlDict", endTime=RESTART_TIME)).build_at(
        tmp_path / "first_half"
    )
    first_half_run = run(first_half, solver)
    restart = (
        first_half_run.case
        | patch("system/controlDict", startFrom="latestTime", endTime=RESTART_END_TIME)
    ).build_at(tmp_path / "restart")

    restarted = run(restart, solver)

    time_dirs = sorted(p.name for p in restarted.case.path.iterdir() if p.name[0].isdigit())
    assert time_dirs == ["0", "0.01", "0.02"], f"{solver.__name__}: time directories {time_dirs}"
    for name in ("p", "U"):
        assert_close(
            restarted.at(RESTART_END_TIME)[name],
            uninterrupted.at(RESTART_END_TIME)[name],
            peak_fraction,
            f"{solver.__name__}: {name} at 0.02 after the restart from 0.01",
        )
