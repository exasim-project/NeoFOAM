# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The flux projection: ``initCorrectPhi.H`` at start-up and ``correctPhi.H`` after a move.

interFoam projects the face flux onto a divergence-free field in two places, and
this module pins both:

* **before the time loop**, unconditionally — ``initCorrectPhi.H`` has no
  enclosing ``if``, and the ``correctPhi`` key only chooses which of two
  equivalent ``rAUf`` forms is passed. A case that never mentions ``correctPhi``
  is projected just the same, which is exactly the group of tutorials that needs
  it most (``waterChannel``, ``iobasin``, ``nozzleFlow2D``, …);
* **inside the outer corrector**, after every ``mesh.update()`` that changed the
  mesh, but only when the case asks for ``correctPhi``.

**Cases.** The conftest's ``DIVERGENT`` variant of ``VOF_FOUR_CELL_CHANNEL`` gives the 4-cell
unit-cube row an inlet that supplies 1 m/s into an interior carrying 2 m/s, so
``createPhi(U) = fvc::flux(U)`` is *not* solenoidal (see the derivation on the
test). Its PIMPLE dict never mentions ``correctPhi`` — that is the point. The
moving twins are the package conftest's ``moving(correct_phi=False)`` and
``moving(correct_phi=True)``; they differ in that one key alone.

The start-up assertion reads the session-scoped staged-init dump from
``conftest.py``. The two moving assertions need whole time loops, so they go
through ``_dynamic_mesh_worker.py`` (one ``Foam::Time`` per process) and count
``pcorr`` solves in its captured output — every ``fvMatrix::solve`` prints one
``Solving for pcorr`` line, so the count *is* the number of projections. The
worker is reused as-is: it runs the solver, which is all that is needed here.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
from _helpers import run_python

from .conftest import VOF_FOUR_CELL_CHANNEL, BuiltCase, moving

_HERE = Path(__file__).parent
_WORKER = _HERE / "_dynamic_mesh_worker.py"

#: ``system/controlDict``: endTime 1, deltaT 0.25, ``adjustTimeStep no``.
_TIME_STEPS = 4


def _pcorr_solves(correct_phi: bool, tmp_path_factory: pytest.TempPathFactory) -> int:
    """Run the moving case with/without ``correctPhi`` through the solver; count solves."""
    name = "movingCorrectPhi" if correct_phi else "moving"
    pipeline = VOF_FOUR_CELL_CHANNEL | moving(correct_phi=correct_phi)
    run_dir = pipeline.build_at(tmp_path_factory.mktemp(name) / "case").path
    subprocess.run(
        ["blockMesh", "-case", str(run_dir)], check=True, capture_output=True, timeout=300
    )
    proc = run_python(_WORKER, run_dir, str(run_dir))
    return proc.stdout.count("Solving for pcorr")


# --- initCorrectPhi.H: before the time loop, whatever correctPhi says ------


def test_the_startup_projection_runs_on_a_case_that_never_sets_correct_phi(
    vof_four_cell_channel_divergent: BuiltCase,
) -> None:
    """A case with ``correctPhi`` unset still gets its start-up flux projected.

    ``0/U`` feeds 1 m/s through the unit-area inlet into an interior at 2 m/s,
    so ``createPhi(U)`` is 2 on all three internal faces and 2 out of the far
    wall — twice what is fed in, and ``div(phi) = 4 1/s`` in the first cell.
    ``CorrectPhi`` first balances the outflow (``adjustPhi``: the zero-gradient
    wall is the only adjustable patch, so its 2 is scaled to 1) and then solves
    ``pcorr``; the only solenoidal flux left in a 1-D duct fed 1 m/s over unit
    area is 1 on every internal face.

    ``rtol`` is the ``pcorr`` solver tolerance from ``system/fvSolution``; the
    unprojected value this has to tell apart is 2.
    """
    assert vof_four_cell_channel_divergent.result["dynamic_mesh_controls"]["correctPhi"] is False
    np.testing.assert_allclose(
        vof_four_cell_channel_divergent.internal("phi"),
        [1.0, 1.0, 1.0],
        rtol=1e-5,
        atol=0,
        err_msg="divergent: the start-up projection did not close the flux",
    )


# --- correctPhi.H: after every mesh move, only when the case asks ----------


@pytest.mark.parametrize(
    "correct_phi, expected_projections",
    [
        # One projection before the time loop plus one per time step: the mesh
        # moves on every step (solidBody oscillation) and
        # `moveMeshOuterCorrectors` is off, so `mesh.update()` runs once per step.
        pytest.param(True, 1 + _TIME_STEPS, id="correctPhi_yes"),
        # The same case with `correctPhi no`: the mesh still moves every step, but
        # native skips the re-projection, so only initCorrectPhi.H's single solve
        # is left.
        pytest.param(False, 1, id="correctPhi_no"),
    ],
)
def test_a_moving_mesh_reprojects_the_flux_only_when_correct_phi_is_set(
    tmp_path_factory: pytest.TempPathFactory, correct_phi: bool, expected_projections: int
) -> None:
    assert _pcorr_solves(correct_phi, tmp_path_factory) == expected_projections
