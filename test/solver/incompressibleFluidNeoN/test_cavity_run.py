# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""End-to-end cavity run test for the framework ``incompressibleFluidNeoN`` solver.

Builds the lid-driven-cavity case (``test/setup_pimple``) with the ``casebuild``
pipeline — short-transient ``controlDict`` timings + ``blockMesh`` — then runs the
framework solver in an isolated subprocess (NeoN/Kokkos + OpenFOAM keep per-process
global state that does not survive a second in-process run), and asserts the run
completed with finite ``p`` / ``U`` output fields.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from _helpers import FPE_TRAP_OFF, run_solver

from neofoam.tooling.casebuild import block_mesh, from_template, patch

# Short transient: fixed steps (deltaT 0.005) over 100 steps exercises the full
# outer-PIMPLE / inner-PISO machinery while staying fast.
END_TIME = 0.5
N_STEPS = 100  # END_TIME / deltaT


def test_incompressibleFluidNeoN_cavity_runs(tmp_path: Path) -> None:
    """The framework NeoN solver completes the cavity case with finite fields."""
    repo_root = Path(__file__).parents[3]
    source_case = repo_root / "test" / "setup_pimple"
    case = (
        from_template(source_case)
        | patch("system/controlDict", endTime=END_TIME, writeInterval=N_STEPS)
        | block_mesh()
    ).build_at(tmp_path / "cavity")

    neon = run_solver("incompressibleFluidNeoN", case, env=FPE_TRAP_OFF)

    assert "End" in neon.stdout
    assert neon.time == END_TIME
    assert np.all(np.isfinite(neon.p)), "p contains non-finite values"
    assert np.all(np.isfinite(neon.U)), "U contains non-finite values"
    assert float(np.max(np.abs(neon.U))) > 0.0, "U stayed identically zero"
