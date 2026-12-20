# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""End-to-end: the ``patch`` and ``line`` sources against a solved lid-driven cavity.

**Integration, real OpenFOAM.** ``test_fields.py`` pins what a source *is*;
only a live mesh can pin what it *reads* — that a patch table sees the patch's
own boundary values on the patch's own face areas, and that a probe lands its
points where the spec put them. ``cases/sources/system/postProcess.yaml``
declares one table per source shape and the solver evaluates them all in one run.

**The mesh.** ``CAVITY_3X3`` (``test/_templates/meshes.py``, shared with
``test/solver/incompressibleFluid``) is 3x3x1 uniform cells in a
0.1 x 0.1 x 0.01 m box, with the lid on ``movingWall``. blockMesh numbers cells
with ``x`` fastest, so cells 6..8 are the row under the lid, and ``p`` is
``zeroGradient`` there — the patch value of a face *is* its cell value. That
makes every expectation a closed-form number off the written internal field,
computed without going through the code under test.

**Tolerances.** ``_RTOL`` is the ASCII round-trip of the written ``0.003/p`` at
the cavity's ``writePrecision 16``, with several decades of headroom. The probe's
end points lie *on* a wall, where ``cellPoint`` interpolation returns the
boundary condition itself and not a weighted sum, so those are compared with an
absolute tolerance that only covers the CSV round-trip.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from _helpers import run_solver
from solver.incompressibleFluid.solved_case import cavity

from neofoam.tooling.casebuild import copy

#: The cavity solved for three steps, with one table per source shape declared on it.
_CAVITY = cavity() | copy(Path(__file__).parents[1] / "cases" / "sources", ".")

#: The blockMeshDict's box: 0.1 x 0.1 x 0.01 m.
_MESH_VOLUME = 1e-4

#: One lid face of the 3x3x1 mesh: (0.1 / 3) x 0.01 m.
_LID_FACE_AREA = 0.1 / 3 * 0.01

#: The whole lid: 0.1 x 0.01 m, and ``U`` on it is ``fixedValue (1 0 0)``.
_LID_INTEGRAL_U = (1e-3, 0.0, 0.0)

#: The cells under the lid, in blockMesh's ``x``-fastest numbering.
_LID_CELLS = slice(6, 9)

#: The last written time of the run below.
_LAST_TIME = 0.003

#: See the module docstring: ASCII round-trip of ``writePrecision 16``.
_RTOL = 1e-10

#: The probe's end points sit on a wall, so their value is the BC verbatim.
_BC_ATOL = 1e-9


def test_summing_the_cell_measure_is_the_mesh_volume(tmp_path: Path) -> None:
    case = _CAVITY.build_at(tmp_path / "cavity")

    solved = run_solver("incompressibleFluid", case)

    table = solved.table("mesh_volume")
    assert list(table) == ["time", "mesh_volume"]
    assert table["mesh_volume"][-1] == pytest.approx(_MESH_VOLUME, rel=_RTOL)


def test_a_patch_table_writes_one_row_per_write_step(tmp_path: Path) -> None:
    case = _CAVITY.build_at(tmp_path / "cavity")

    solved = run_solver("incompressibleFluid", case)

    table = solved.table("wall_p")
    assert list(table) == ["time", "wall_p"]
    assert table["time"] == pytest.approx(np.array([0.001, 0.002, 0.003]))


def test_the_patch_row_is_p_on_the_lid_faces_times_their_area(tmp_path: Path) -> None:
    case = _CAVITY.build_at(tmp_path / "cavity")

    solved = run_solver("incompressibleFluid", case)

    assert solved.time == _LAST_TIME
    lid_integral = solved.p[_LID_CELLS].sum() * _LID_FACE_AREA
    assert solved.table("wall_p")["wall_p"][-1] == pytest.approx(lid_integral, rel=_RTOL)


def test_the_patch_row_is_the_boundary_value_and_not_the_owner_cell_value(tmp_path: Path) -> None:
    case = _CAVITY.build_at(tmp_path / "cavity")

    solved = run_solver("incompressibleFluid", case)

    # the lid's own value is (1 0 0) everywhere while the cells under it are
    # not, so only a boundary-value read integrates to the lid area exactly
    table = solved.table("wall_U")
    assert list(table) == ["time", "wall_U_0", "wall_U_1", "wall_U_2"]
    integral = [table[f"wall_U_{i}"][-1] for i in range(3)]
    assert integral == pytest.approx(_LID_INTEGRAL_U, rel=_RTOL, abs=_BC_ATOL)


def test_a_probe_writes_one_row_per_sample_point_per_write_step(tmp_path: Path) -> None:
    case = _CAVITY.build_at(tmp_path / "cavity")

    solved = run_solver("incompressibleFluid", case)

    profile = solved.table("u_profile")
    assert list(profile) == ["time", "x", "y", "z", "magU"]
    assert np.sum(profile["time"] == _LAST_TIME) == 5


def test_the_probe_end_points_carry_the_wall_boundary_conditions(tmp_path: Path) -> None:
    case = _CAVITY.build_at(tmp_path / "cavity")

    solved = run_solver("incompressibleFluid", case)

    profile = solved.table("u_profile")
    last = profile["time"] == _LAST_TIME
    y, speed = profile["y"][last], profile["magU"][last]
    assert (y[0], speed[0]) == pytest.approx((0.0, 0.0), abs=_BC_ATOL)  # the no-slip wall
    assert (y[-1], speed[-1]) == pytest.approx((0.1, 1.0), abs=_BC_ATOL)  # the lid


def test_a_probe_that_leaves_the_mesh_writes_only_the_points_inside_it(tmp_path: Path) -> None:
    case = _CAVITY.build_at(tmp_path / "cavity")

    solved = run_solver("incompressibleFluid", case)

    profile = solved.table("u_profile_outside")
    y = profile["y"][profile["time"] == _LAST_TIME]
    # the spec asks for five points spanning y = -0.05 .. 0.15
    assert 0 < len(y) < 5
    assert np.all((y >= 0.0) & (y <= 0.1))
