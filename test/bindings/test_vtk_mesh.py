# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``vtk_cells``, ``vtk_patches`` and ``patch_values``: an OpenFOAM mesh as VTK arrays.

``cases/polyhedralCells`` is a hand-made polyMesh of three cells: a polyhedron
``[0,1]x[0,2]x[0,1]`` (cell 0; its ``+x`` side is two faces, its ``z`` sides
pentagons, so no primitive shape matches) beside two unit hexahedra
``[1,2]x[0,1]x[0,1]`` and ``[1,2]x[1,2]x[0,1]``. Its patches are ``left`` (1 face),
``right`` (2) and ``walls`` (10). The expectations are the case's own numbers;
the cell volumes (2, 1, 1) come from VTK, which computes a polyhedron's volume
from its faces, so they prove the faces close the cell (``rtol=1e-12``: round-off
on unit coordinates).

Each export runs in a subprocess (:mod:`_vtk_mesh_worker`, one ``Foam::Time`` per
process), once on pybFoam's ``fvMesh`` and once on the NeoN runtime's
``runtime.mesh``: both meshes go into the same binding. Serial executor only.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkUnstructuredGrid
from vtkmodules.vtkFiltersVerdict import vtkCellSizeFilter

from neofoam.tooling.casebuild import from_template

_HERE = Path(__file__).parent
_WORKER = _HERE / "_vtk_mesh_worker.py"
_CASE = _HERE / "cases" / "polyhedralCells"

VTK_HEXAHEDRON = 12
VTK_POLYHEDRON = 42
SOURCES = [pytest.param("pybfoam", id="pybFoam-fvMesh"), pytest.param("runtime", id="runtime-mesh")]


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, np.ndarray]]:
    """The arrays each source exports, from a writable copy of the case."""
    case = from_template(_CASE).build_at(tmp_path_factory.mktemp("polyhedralCells") / "case").path
    arrays = {}
    for source in ("pybfoam", "runtime"):
        result = subprocess.run(
            [sys.executable, str(_WORKER), str(case), source],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=600,
        )
        assert result.returncode == 0, f"{source} failed:\n{result.stdout}\n{result.stderr}"
        with np.load(case / f"{source}.npz") as saved:
            arrays[source] = dict(saved)
    return arrays


def _grid(arrays: dict[str, np.ndarray]) -> vtkUnstructuredGrid:
    """The exported cells as a VTK grid, polyhedra with their faces."""
    grid = vtkUnstructuredGrid()
    points = vtkPoints()
    points.SetData(numpy_to_vtk(arrays["points"], deep=True))
    grid.SetPoints(points)
    cells = vtkCellArray()
    cells.SetData(
        numpy_to_vtkIdTypeArray(arrays["offsets"], deep=True),
        numpy_to_vtkIdTypeArray(arrays["connectivity"], deep=True),
    )
    faces = vtkCellArray()
    faces.SetData(
        numpy_to_vtkIdTypeArray(arrays["faces_offsets"], deep=True),
        numpy_to_vtkIdTypeArray(arrays["faces_connectivity"], deep=True),
    )
    cell_faces = vtkCellArray()
    cell_faces.SetData(
        numpy_to_vtkIdTypeArray(arrays["faces_cell_offsets"], deep=True),
        numpy_to_vtkIdTypeArray(arrays["faces_cell_faces"], deep=True),
    )
    types = numpy_to_vtk(arrays["cell_types"], deep=True, array_type=3)  # VTK_UNSIGNED_CHAR
    grid.SetPolyhedralCells(types, cells, cell_faces, faces)
    return grid


@pytest.mark.parametrize("source", SOURCES)
def test_vtk_cells_keeps_the_polyhedron(exported: dict, source: str) -> None:
    arrays = exported[source]

    assert list(arrays["cell_types"]) == [VTK_POLYHEDRON, VTK_HEXAHEDRON, VTK_HEXAHEDRON]
    assert list(arrays["faces_cell_offsets"]) == [0, 7, 7, 7]


@pytest.mark.parametrize("source", SOURCES)
def test_vtk_cells_polyhedron_lists_its_ten_points(exported: dict, source: str) -> None:
    arrays = exported[source]

    polyhedron = arrays["connectivity"][arrays["offsets"][0] : arrays["offsets"][1]]

    assert sorted(polyhedron) == list(range(10))


@pytest.mark.parametrize("source", SOURCES)
def test_vtk_cells_volumes_in_vtk(exported: dict, source: str) -> None:
    sizes = vtkCellSizeFilter()
    sizes.SetInputData(_grid(exported[source]))

    sizes.Update()

    assert_allclose(
        vtk_to_numpy(sizes.GetOutput().GetCellData().GetArray("Volume")),
        [2.0, 1.0, 1.0],
        rtol=1e-12,
        err_msg=f"polyhedralCells ({source}): the cell volumes VTK computes",
    )


@pytest.mark.parametrize(
    ("patch", "index", "types"),
    [
        pytest.param("left", 0, [9], id="left"),
        pytest.param("right", 1, [9, 9], id="right"),
        pytest.param("walls", 2, [9, 9, 7, 7, 9, 9, 9, 9, 9, 9], id="walls"),
    ],
)
def test_vtk_patches_exports_each_patch_s_faces(
    exported: dict, patch: str, index: int, types: list[int]
) -> None:
    arrays = exported["pybfoam"]

    assert int(arrays[f"patch_{patch}_index"]) == index
    assert list(arrays[f"patch_{patch}_cell_types"]) == types


def test_vtk_patches_points_are_the_patch_s_own(exported: dict) -> None:
    arrays = exported["pybfoam"]

    assert_array_equal(
        arrays["patch_right_points"][arrays["patch_right_connectivity"]],
        [[2, 0, 0], [2, 1, 0], [2, 1, 1], [2, 0, 1], [2, 1, 0], [2, 2, 0], [2, 2, 1], [2, 1, 1]],
        err_msg="polyhedralCells: the faces of patch right",
    )


@pytest.mark.parametrize(
    ("field", "index", "values"),
    [
        pytest.param("T", 0, [300.0], id="T-left"),
        pytest.param("T", 1, [400.0, 400.0], id="T-right"),
        pytest.param("U", 0, [[4.0, 5.0, 6.0]], id="U-left"),
        pytest.param("U", 1, [[1.0, 2.0, 3.0]] * 2, id="U-right-zeroGradient"),
    ],
)
def test_patch_values_reads_the_field_on_each_patch(
    exported: dict, field: str, index: int, values: list
) -> None:
    assert_array_equal(
        exported["pybfoam"][f"values_{field}_{index}"],
        values,
        err_msg=f"polyhedralCells: {field} on patch {index}",
    )
