# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Spec for the OpenFOAM handlers of the iteration state (``neofoam.foam.iteration_state``).

**Integration, real OpenFOAM.** The FSI test case ``_templates.fluid.FSI_WALL``
is region ``fluid``, the unit square in 4 x 4 cells, one cell thick, with a
displacementLaplacian moving mesh: ``U`` with a fixedValue ``top`` at
``(1, 0, 0)``, ``p`` uniform 2. A pass changes the cells and the fixedValue patch
(OpenFOAM's ``=`` would leave that one as it is) or moves the mesh; the snapshot
taken before restores it exactly. Without ``constant/fluid/dynamicMeshDict``
the region's mesh is a static one, which a snapshot leaves alone.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pybFoam as pyf
import pytest
from _helpers import run, tool
from _templates.fluid import FSI_WALL

import neofoam.foam.iteration_state  # noqa: F401
from neofoam.framework.coupling import IterationState


@pytest.fixture(scope="module")
def meshed_case(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A copy of ``fsiWall`` with region ``fluid`` meshed, shared by the module."""
    case = tmp_path_factory.mktemp("iteration_state") / "fsiWall"
    # the fluid of the FSI test case, read without its coupling
    run(FSI_WALL.build_at(case), tool("blockMesh", "-region", "fluid"))
    return case


@pytest.fixture(scope="module")
def times() -> list[Any]:
    """The cases' ``Time`` objects, alive until the module ends."""
    # a mesh refers to its Time; pytest drops a function fixture's value only after the
    # fixture's teardown, so a Time local to that fixture would die first
    return []


def _region_mesh(case: Path, times: list[Any]) -> Any:
    """Region ``fluid``'s mesh, the one ``constant/fluid/dynamicMeshDict`` selects."""
    time = pyf.Time(str(case), ".")
    times.append(time)
    io = pyf.IOobject("fluid", time.timeName(), time, pyf.IOobject.MUST_READ)
    return pyf.dynamicFvMesh.New(io)


@pytest.fixture
def mesh(meshed_case: Path, tmp_path: Path, times: list[Any]) -> Any:
    """Region ``fluid``'s moving mesh, of a fresh copy of the meshed case."""
    case = tmp_path / "fsiWall"
    shutil.copytree(meshed_case, case)
    return _region_mesh(case, times)


@pytest.fixture
def static_mesh(meshed_case: Path, tmp_path: Path, times: list[Any]) -> Any:
    """Region ``fluid``'s mesh without a ``dynamicMeshDict``: a static one."""
    case = tmp_path / "fsiWall"
    shutil.copytree(meshed_case, case)
    (case / "constant" / "fluid" / "dynamicMeshDict").unlink()
    return _region_mesh(case, times)


def _copy(values: Any) -> np.ndarray:
    """A copy of a pybFoam field's values."""
    # np.array of a pybFoam field is a view of the OpenFOAM storage
    return np.asarray(values).copy()


@pytest.mark.parametrize(
    "kind, name, patch",
    [
        pytest.param(pyf.volVectorField, "U", "top", id="vector, fixedValue patch"),
        pytest.param(pyf.volScalarField, "p", "top", id="scalar, zeroGradient patch"),
    ],
)
def test_a_snapshot_restores_the_cells_and_the_patch_of_a_field(
    mesh: Any, kind: Any, name: str, patch: str
) -> None:
    fields = {name: kind.read_field(mesh, name)}
    field = fields[name]
    cells, values = _copy(field["internalField"]), _copy(field[patch])
    state = IterationState()
    state.declare(name)
    snapshot = state.snapshot(fields)
    np.asarray(field["internalField"])[:] = 7.0
    np.asarray(field[patch])[:] = 5.0

    snapshot.restore(fields)

    assert fields[name] is field
    np.testing.assert_array_equal(np.asarray(field["internalField"]), cells)
    np.testing.assert_array_equal(np.asarray(field[patch]), values, err_msg=f"{name} on {patch}")


def test_a_snapshot_restores_a_surface_field(mesh: Any) -> None:
    fields = {
        "pf": pyf.surfaceScalarField(pyf.fvc.interpolate(pyf.volScalarField.read_field(mesh, "p")))
    }
    face_values = _copy(fields["pf"]["internalField"])
    state = IterationState()
    state.declare("pf")
    snapshot = state.snapshot(fields)
    np.asarray(fields["pf"]["internalField"])[:] = 7.0

    snapshot.restore(fields)

    np.testing.assert_array_equal(np.asarray(fields["pf"]["internalField"]), face_values)


def test_a_snapshot_moves_a_moving_mesh_back(mesh: Any) -> None:
    points, volumes = _copy(mesh.points()), _copy(mesh.V())
    state = IterationState()
    state.declare(mesh=mesh)
    snapshot = state.snapshot({})
    mesh.movePoints(pyf.vectorField(points * [1.5, 1.0, 1.0]))
    assert not np.allclose(np.asarray(mesh.V()), volumes)

    snapshot.restore({})

    np.testing.assert_array_equal(np.asarray(mesh.points()), points)
    np.testing.assert_array_equal(np.asarray(mesh.V()), volumes)


def test_a_snapshot_of_a_static_mesh_restores_nothing(static_mesh: Any) -> None:
    points = _copy(static_mesh.points())
    state = IterationState()
    state.declare(mesh=static_mesh)
    snapshot = state.snapshot({})

    snapshot.restore({})

    assert not static_mesh.moving(), "restore moved the points of a static mesh"
    np.testing.assert_array_equal(np.asarray(static_mesh.points()), points)
