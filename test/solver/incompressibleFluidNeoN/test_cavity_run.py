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
