# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``vtk_cells`` and ``vtk_patches``: an OpenFOAM mesh as VTK arrays, and its fields' patch values.

``cases/polyhedralCells`` is a hand-made polyMesh of three cells: a polyhedron
``[0,1]x[0,2]x[0,1]`` (cell 0; its ``+x`` side is two faces, its ``z`` sides
pentagons, so no primitive shape matches) beside two unit hexahedra
``[1,2]x[0,1]x[0,1]`` and ``[1,2]x[1,2]x[0,1]``. Its patches are ``left`` (1 face),
``right`` (2) and ``walls`` (10). The expectations are the case's own numbers;
the cell volumes (2, 1, 1) come from VTK, which computes a polyhedron's volume
from its faces, so they prove the faces close the cell (``rtol=1e-12``: round-off
on unit coordinates).

Each export runs in a process of its own (``_helpers.run``, one ``Foam::Time`` per
process), once on pybFoam's ``fvMesh`` and once on the NeoN runtime's
``runtime.mesh``: both meshes go into the same binding. Serial executor only. The
``pybfoam`` export also holds the VTKHDF hook's ``_boundary_values`` of ``0/T`` and ``0/U``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import neon._neon as nn
import numpy as np
import pybFoam as pyf
import pytest
from _helpers import run
from _templates.fluid import static_case
from numpy.testing import assert_allclose, assert_array_equal
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkUnstructuredGrid
from vtkmodules.vtkFiltersVerdict import vtkCellSizeFilter

from neofoam import neofoam_bindings as nfb
from neofoam.fields.bc import FixedValueBC, NoSlipBC, ZeroGradientBC
from neofoam.solver.vtkhdf_output import _boundary_values
from neofoam.tooling.casebuild import Dim, field, from_template

_HERE = Path(__file__).parent
#: The committed polyMesh, the case's dictionaries, and a T and U with a value per patch.
_CASE = (
    from_template(_HERE / "cases" / "polyhedralCells")
    | static_case()
    | field(
        "T",
        dimensions=Dim.TEMPERATURE,
        internal=[310.0, 320.0, 330.0],
        bc={
            "left": FixedValueBC(value=300.0),
            "right": FixedValueBC(value=400.0),
            "walls": ZeroGradientBC(),
        },
    )
    | field(
        "U",
        dimensions=Dim.VELOCITY,
        internal=(1.0, 2.0, 3.0),
        bc={
            "left": FixedValueBC(value=(4.0, 5.0, 6.0)),
            "right": ZeroGradientBC(),
            "walls": NoSlipBC(),
        },
    )
)

VTK_HEXAHEDRON = 12
VTK_POLYHEDRON = 42
SOURCES = [pytest.param("pybfoam", id="pybFoam-fvMesh"), pytest.param("runtime", id="runtime-mesh")]


def _arrays(mesh: Any) -> dict[str, np.ndarray]:
    """The cells, the polyhedra's faces and each patch's arrays, flat by name."""
    cells = nfb.vtk_cells(mesh)
    arrays = {key: cells[key] for key in ("points", "connectivity", "offsets", "cell_types")}
    arrays.update({f"faces_{key}": value for key, value in cells["faces"].items()})
    for patch in nfb.vtk_patches(mesh):
        for key in ("points", "connectivity", "offsets", "cell_types"):
            arrays[f"patch_{patch['name']}_{key}"] = patch[key]
        arrays[f"patch_{patch['name']}_index"] = np.array(patch["index"])
    return {name: np.asarray(values).copy() for name, values in arrays.items()}


def export_runtime_mesh() -> dict[str, np.ndarray]:
    """The arrays of the NeoN runtime's mesh of the case in the cwd."""
    arguments = pyf.argList(["vtk_mesh"])
    time = pyf.Time(arguments)  # refers to the arguments: keep both alive
    nn.initialize(["neon"])
    runtime = nfb.create_adapter_run_time(time, "Serial")
    return _arrays(runtime.mesh)


def export_fvmesh() -> dict[str, np.ndarray]:
    """The arrays of pybFoam's mesh of the case in the cwd, and the patch values of T and U."""
    arguments = pyf.argList(["vtk_mesh"])
    time = pyf.Time(arguments)  # the mesh refers to the time, the time to the arguments
    mesh = pyf.fvMesh(time)
    arrays = _arrays(mesh)
    patches = [(patch["index"], patch["name"]) for patch in nfb.vtk_patches(mesh)]
    for name, kind in (("T", pyf.volScalarField), ("U", pyf.volVectorField)):
        for (index, _), values in _boundary_values(kind.read_field(mesh, name), patches).items():
            arrays[f"values_{name}_{index}"] = np.asarray(values).copy()
    return arrays


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, np.ndarray]]:
    """The arrays each source exports, from a writable copy of the case."""
    case = _CASE.build_at(tmp_path_factory.mktemp("polyhedralCells") / "case")
    return {"pybfoam": run(case, export_fvmesh), "runtime": run(case, export_runtime_mesh)}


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
def test_vtkhdf_boundary_values_reads_the_field_on_each_patch(
    exported: dict, field: str, index: int, values: list
) -> None:
    assert_array_equal(
        exported["pybfoam"][f"values_{field}_{index}"],
        values,
        err_msg=f"polyhedralCells: {field} on patch {index}",
    )
