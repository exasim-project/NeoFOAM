# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``incompressibleFluid`` with a ``vtkhdf:`` block writes the cavity as VTKHDF.

The solved cavity is :mod:`solved_case`'s ``cavity3x3`` (3x3x1 cells, three steps of
0.001 s, a time directory per step, ``writePrecision 12``) with
``cases/vtkhdfCavity/system/controlDict.yaml`` over it: ``p`` and ``U``, all patches.
The writer itself (layout, compression, restart, MPI) is tested in NeoN
(``neon.vtkhdf``); here what the solver hands it: a step at the start and per write
time, the cells' values equal to the time directory's, the lid's value on its patch,
and the case index VTK reads. The time directory is ASCII at 12 digits, so the cells
compare to ``rtol=1e-11``; the VTKHDF values are float64 of the same state.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from numpy.testing import assert_allclose
from vtkmodules.vtkIOHDF import vtkHDFReader

from neofoam.tooling.casebuild import CaseDir

from .solved_case import solved_cavity

OVERLAY = Path(__file__).parent / "cases" / "vtkhdfCavity"


@pytest.fixture(scope="module")
def cavity(tmp_path_factory: pytest.TempPathFactory) -> CaseDir:
    """The cavity solved with VTKHDF output."""
    return solved_cavity(tmp_path_factory.mktemp("vtkhdf") / "cavity", declarations_dir=OVERLAY)


def test_vtkhdf_cavity_has_a_step_per_write_time_and_the_start(cavity: CaseDir) -> None:
    with h5py.File(cavity.path / "VTK" / "internalMesh.vtkhdf", "r") as f:
        times = f["VTKHDF/Steps/Values"][()]

    assert_allclose(times, [0.0, 0.001, 0.002, 0.003], rtol=1e-12, err_msg="cavity: step times")


@pytest.mark.parametrize("name", ["p", "U"])
def test_vtkhdf_cavity_cells_hold_the_last_time_directory(cavity: CaseDir, name: str) -> None:
    expected = cavity.read_field(name, time="0.003")

    with h5py.File(cavity.path / "VTK" / "internalMesh.vtkhdf", "r") as f:
        start = f[f"VTKHDF/Steps/CellDataOffsets/{name}"][-1]
        written = f[f"VTKHDF/CellData/{name}"][start : start + 9]

    assert_allclose(written, expected, rtol=1e-11, atol=1e-14, err_msg=f"cavity: {name} at 0.003")


def test_vtkhdf_cavity_lid_patch_holds_the_lid_velocity(cavity: CaseDir) -> None:
    with h5py.File(cavity.path / "VTK" / "patches" / "movingWall.vtkhdf", "r") as f:
        n_faces = int(f["VTKHDF/NumberOfCells"][0])
        U = f["VTKHDF/CellData/U"][()]

    assert n_faces == 3
    assert_allclose(U, np.tile([1.0, 0.0, 0.0], (4 * 3, 1)), err_msg="cavity: U on the lid")


def test_vtkhdf_cavity_case_index_joins_cells_and_patches(cavity: CaseDir) -> None:
    reader = vtkHDFReader()
    reader.SetFileName(str(cavity.path / "VTK" / "case.vtkhdf"))

    reader.UpdateTimeStep(0.003)

    collection = reader.GetOutput()
    assert collection.GetNumberOfPartitionedDataSets() == 3  # cells, movingWall, fixedWalls
    assert collection.GetPartition(0, 0).GetNumberOfCells() == 9
