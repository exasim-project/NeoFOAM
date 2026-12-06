# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``incompressibleFluid`` with a ``vtkhdf:`` block writes the cavity as VTKHDF.

The solved cavity is :mod:`solved_case`'s ``cavity()`` (3x3x1 cells, three steps of
0.001 s, a time directory per step, ``writePrecision 16``) with a ``system/controlDict.yaml``
asking for ``p`` and ``U`` on all patches. The writer itself (layout, compression, restart,
MPI) is tested in NeoN (``neon.vtkhdf``); here what the solver hands it: a step at the start
and per write time, the cells' values equal to the time directory's, the lid's value on its
patch (exact: a fixed value), and the case index VTK reads. The cells compare with
``assert_close`` at ``1e-14`` of the field's peak: the time directory is ASCII at 16 digits,
the VTKHDF values float64 of the same state, so the round trip costs ~1e-16 and the
tolerance leaves two decades of headroom.

A restart decides per file whether it has the start step: one file a step behind
(``movingWall`` cut back to 0.001 with NeoN's own writer, as a run stopped in the
middle of a write leaves it) gets the start step, the others not, and the case index,
which keeps the steps every file has, keeps all four. Files with different steps before
the start (patches added on a restart) are refused, since that index would have none.
:func:`initialize_elsewhere` adds the output from another directory, so it must follow
``case_dir`` there, and counts the boundary exports (once per field and write, not per patch).
Every run is a process of its own (``_helpers.run``): one ``Foam::Time`` per process.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from _compare import assert_close
from _helpers import Run, run
from _solver_cases import solve_fluid_case
from numpy.testing import assert_allclose, assert_array_equal
from vtkmodules.vtkIOHDF import vtkHDFReader

from neofoam.solver import vtkhdf_output
from neofoam.solver.incompressibleFluid.create_fields import create_init
from neofoam.tooling.casebuild import CaseDir, patch, write

from .solved_case import cavity

#: The cavity with VTKHDF output of p and U on all patches (float64, deflate level 1).
VTKHDF_CAVITY = cavity() | write("system/controlDict.yaml", {"vtkhdf": {"fields": ["p", "U"]}})
ALL_STEPS = [0.0, 0.001, 0.002, 0.003]


def _steps(path: Path) -> list[float]:
    """The step times of a VTKHDF file."""
    with h5py.File(path, "r") as f:
        return list(f["VTKHDF/Steps/Values"][()])


def _cut_back(path: Path, time: float) -> None:
    """Drop the steps of a VTKHDF file after ``time``, through NeoN's writer."""
    from neon.vtkhdf import UnstructuredMesh, VtkHdfWriter  # noqa: PLC0415

    with h5py.File(path, "r") as f:
        root = f["VTKHDF"]
        mesh = UnstructuredMesh(
            *(root[name][()] for name in ("Points", "Connectivity", "Offsets", "Types"))
        )
    VtkHdfWriter(path, mesh, restart_time=time)


def solve_expecting_error() -> str:
    """Run the solver in the case and return the message of the error it stops with."""
    try:
        solve_fluid_case()
    except ValueError as error:
        return str(error)
    raise AssertionError("incompressibleFluid ran to the end")


def initialize_elsewhere(elsewhere: str) -> list[str]:
    """Initialize the case in the cwd, then add its VTKHDF output from *elsewhere*.

    Returns the fields the boundary export was called for, sorted.
    """
    case = Path.cwd()
    boundary_values = vtkhdf_output._boundary_values
    calls: list[str] = []

    def counted(field: Any, patches: Any) -> Any:
        calls.append(str(field.name()))
        return boundary_values(field, patches)

    vtkhdf_output._boundary_values = counted
    runner = create_init(case_dir=case)
    runner.argv = ["incompressibleFluid"]
    ctx = runner.run()
    os.chdir(elsewhere)
    vtkhdf_output.add_vtkhdf_output(ctx, case_dir=runner.case_dir)
    return sorted(calls)


@pytest.fixture(scope="module")
def solved(tmp_path_factory: pytest.TempPathFactory) -> Run:
    """The cavity solved with VTKHDF output."""
    case = VTKHDF_CAVITY.build_at(tmp_path_factory.mktemp("vtkhdf") / "cavity")
    return run(case, solve_fluid_case)


def test_vtkhdf_cavity_has_a_step_per_write_time_and_the_start(solved: Run) -> None:
    times = _steps(solved.case.path / "VTK" / "internalMesh.vtkhdf")

    assert_allclose(times, ALL_STEPS, rtol=1e-12, err_msg="cavity: step times")


@pytest.mark.parametrize("name", ["p", "U"])
def test_vtkhdf_cavity_cells_hold_the_last_time_directory(solved: Run, name: str) -> None:
    expected = solved.at(0.003)[name]

    with h5py.File(solved.case.path / "VTK" / "internalMesh.vtkhdf", "r") as f:
        start = f[f"VTKHDF/Steps/CellDataOffsets/{name}"][-1]
        written = f[f"VTKHDF/CellData/{name}"][start : start + 9]

    assert_close(written, expected, 1e-14, f"cavity: {name} at 0.003")


def test_vtkhdf_cavity_lid_patch_holds_the_lid_velocity(solved: Run) -> None:
    with h5py.File(solved.case.path / "VTK" / "patches" / "movingWall.vtkhdf", "r") as f:
        n_faces = int(f["VTKHDF/NumberOfCells"][0])
        U = f["VTKHDF/CellData/U"][()]

    assert n_faces == 3
    assert_array_equal(U, np.tile([1.0, 0.0, 0.0], (4 * 3, 1)), err_msg="cavity: U on the lid")


def test_vtkhdf_cavity_case_index_joins_cells_and_patches(solved: Run) -> None:
    reader = vtkHDFReader()
    reader.SetFileName(str(solved.case.path / "VTK" / "case.vtkhdf"))

    reader.UpdateTimeStep(0.003)

    collection = reader.GetOutput()
    assert collection.GetNumberOfPartitionedDataSets() == 3  # cells, movingWall, fixedWalls
    assert collection.GetPartition(0, 0).GetNumberOfCells() == 9


@pytest.fixture(scope="module")
def restarted(tmp_path_factory: pytest.TempPathFactory) -> CaseDir:
    """The cavity solved to 0.003, ``movingWall`` cut back to 0.001, rerun from 0.002."""
    case = VTKHDF_CAVITY.build_at(tmp_path_factory.mktemp("vtkhdf") / "cavity")
    run(case, solve_fluid_case)
    _cut_back(case.path / "VTK" / "patches" / "movingWall.vtkhdf", 0.001)
    patch("system/controlDict", startFrom="startTime", startTime=0.002)(case)
    return run(case, solve_fluid_case).case


@pytest.mark.parametrize("file", ["internalMesh.vtkhdf", "patches/movingWall.vtkhdf"])
def test_vtkhdf_restart_gives_each_file_the_start_step_once(restarted: CaseDir, file: str) -> None:
    times = _steps(restarted.path / "VTK" / file)

    assert_allclose(times, ALL_STEPS, rtol=1e-12, err_msg=f"restarted cavity: steps of {file}")


def test_vtkhdf_restart_case_index_keeps_every_step(restarted: CaseDir) -> None:
    with h5py.File(restarted.path / "VTK" / "case.vtkhdf", "r") as f:
        n_steps = [int(f[f"VTKHDF/Block{i}/Steps"].attrs["NSteps"]) for i in range(3)]

    assert n_steps == [4, 4, 4]


def test_vtkhdf_restart_refuses_patches_the_files_have_not(tmp_path: Path) -> None:
    case = (
        cavity(end_time=0.002)
        | write("system/controlDict.yaml", {"vtkhdf": {"fields": ["p", "U"], "patches": False}})
    ).build_at(tmp_path / "cavity")
    run(case, solve_fluid_case)
    patch("system/controlDict.yaml", **{"vtkhdf.patches": True})(case)
    patch("system/controlDict", startFrom="startTime", startTime=0.001)(case)

    error = run(case, solve_expecting_error)

    assert "hold different steps before the start" in error


@pytest.fixture(scope="module")
def initialized_elsewhere(tmp_path_factory: pytest.TempPathFactory) -> tuple[CaseDir, Path, list]:
    """The cavity initialized, its VTKHDF output added from another directory."""
    root = tmp_path_factory.mktemp("vtkhdf")
    case = VTKHDF_CAVITY.build_at(root / "cavity")
    elsewhere = root / "elsewhere"
    elsewhere.mkdir()
    calls = run(case, initialize_elsewhere, elsewhere=str(elsewhere))
    return case, elsewhere, calls


def test_vtkhdf_output_is_written_into_the_case_dir_not_the_cwd(
    initialized_elsewhere: tuple[CaseDir, Path, list],
) -> None:
    case, elsewhere, _ = initialized_elsewhere

    written = sorted(p.name for p in (case.path / "VTK").glob("*.vtkhdf"))

    assert (written, (elsewhere / "VTK").exists()) == (
        ["case.vtkhdf", "internalMesh.vtkhdf"],
        False,
    )


def test_vtkhdf_output_exports_each_fields_boundary_once_per_write(
    initialized_elsewhere: tuple[CaseDir, Path, list],
) -> None:
    _, _, calls = initialized_elsewhere

    assert calls == ["U", "p"]  # the start step; two patches, one export per field
