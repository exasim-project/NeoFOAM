# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""End-to-end cavity run test for ``incompressibleFluidNeoN`` and ``incompressibleFluid``.

Builds the lid-driven-cavity case (``CASES["setup_pimple"]``) with the ``casebuild``
pipeline — short-transient ``controlDict`` timings + ``blockMesh`` — then runs the
solver in an isolated subprocess (NeoN/Kokkos keep per-process
global state that does not survive a second in-process run), and asserts the run
completed with finite ``p`` / ``U`` output fields.

On two ranks three steps give the serial fields. The momentum predictor is on (the default), so
the first pressure corrector reads the neighbour rank's ``U`` right after its solve.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from _cases.cpp import CASES
from _helpers import FPE_TRAP_OFF, run_solver

from neofoam.tooling.casebuild import block_mesh, patch
from solver.incompressibleFluid.comparison_helpers import (
    DECOMPOSE_IN_TWO,
    SOLVERS,
    relative_l2_error,
)
from solver.incompressibleVoF.parallel_helpers import decompose, reconstruct, run_mpi

# Short transient: fixed steps (deltaT 0.005) over 100 steps exercises the full
# outer-PIMPLE / inner-PISO machinery while staying fast.
END_TIME = 0.5
N_STEPS = 100  # END_TIME / deltaT


@pytest.mark.parametrize("solver", SOLVERS)
def test_cavity_runs_to_finite_fields(tmp_path: Path, solver: str) -> None:
    """The solver completes the cavity case with finite fields."""
    case = (
        CASES["setup_pimple"]
        | patch("system/controlDict", endTime=END_TIME, writeInterval=N_STEPS)
        | block_mesh()
    ).build_at(tmp_path / "cavity")

    run = run_solver(solver, case, env=FPE_TRAP_OFF)

    assert "End" in run.stdout
    assert run.time == END_TIME
    assert np.all(np.isfinite(run.p)), "p contains non-finite values"
    assert np.all(np.isfinite(run.U)), "U contains non-finite values"
    assert float(np.max(np.abs(run.U))) > 0.0, "U stayed identically zero"


_NEON_ON_RANKS = """
import os

os.environ["FOAM_SIGFPE"] = "false"

from neofoam.solver.incompressibleFluidNeoN import run

run(["incompressibleFluidNeoN", "-parallel"])
"""


def test_neon_cavity_on_two_ranks_equals_serial(tmp_path: Path) -> None:
    case = (
        CASES["setup_pimple"]
        | patch("system/controlDict", endTime=0.015, writeInterval=3)
        | block_mesh()
        | DECOMPOSE_IN_TWO
    ).build_at(tmp_path / "cavity")
    serial = run_solver("incompressibleFluidNeoN", case, env=FPE_TRAP_OFF)

    decompose(case.path)
    run_mpi([sys.executable, "-c", _NEON_ON_RANKS], case.path)
    reconstruct(case.path)

    # the linear solves run to 1e-13, in other Krylov iterations on two ranks; measured 8e-14
    for name, expected in (("p", serial.p), ("U", serial.U)):
        error = relative_l2_error(case.read_field(name, time="0.015"), expected)
        assert error < 1e-12, f"{name}: relative L2 difference {error:.2e} to the serial run"
