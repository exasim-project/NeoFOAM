# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The order contract: NeoN's faces of a patch are OpenFOAM's, in OpenFOAM's order.

A coupled instance hands its arrays over in mesh order, and the geometry of its
location comes from the backend: on NeoN from the boundary mesh, flat in patch
order. Region ``right`` of the coupledBlocks tutorial, uncoupled (``UNCOUPLED_RIGHT``;
blockMesh, 6 x 5 cells on [1, 2] x [0, 1] x [0, 0.1], patches of 5 and 6 faces and an
empty one, without faces in either) is read once by NeoN and by OpenFOAM in one process
of its own (``_helpers.run``); NeoN copies OpenFOAM's geometry, so centres, areas and
volumes agree to round-off, face by face: ``GEOMETRY_TOL`` = 5e-13 of the peak, under the
1e-12 m of the largest coordinate, 1.92 m.
"""

import numpy as np
import pytest
from _compare import assert_close
from _helpers import run
from _templates.heat import UNCOUPLED_RIGHT

from neofoam.solver.heatConductionNeoN import heatConductionNeoN
from neofoam.solver.neon_runtime import NeoNGeometry
from solver.heatConductionNeoN._runs import build_meshed

#: A fraction of the peak (see the module docstring).
GEOMETRY_TOL = 5e-13


def read_geometry(mesh_region: str) -> dict[str, dict[str, np.ndarray]]:
    """NeoN's and OpenFOAM's face centres and areas per patch and the cells', by quantity."""
    ctx = heatConductionNeoN.instantiate(
        argv=["heatConductionNeoN"], mesh_region=mesh_region
    ).initialize()
    runtime = ctx.models["neon_runtime"]
    mesh, neon = runtime.mesh, NeoNGeometry(runtime)
    boundary = mesh.boundary()
    geometry = {
        "cells": {
            "neon centres": np.asarray(neon.cell_centres()).copy(),
            "neon volumes": np.asarray(neon.cell_volumes()).copy(),
            "foam centres": np.asarray(mesh.C().internalField()).copy(),
            "foam volumes": np.asarray(mesh.V()).copy(),
        }
    }
    for index in range(len(boundary)):
        name = str(boundary[index].name())
        geometry[name] = {
            "neon centres": np.asarray(neon.face_centres(name)).copy(),
            "neon areas": np.asarray(neon.face_areas(name)).copy(),
            "foam centres": np.asarray(mesh.Cf()[name]).copy(),
            "foam areas": np.asarray(mesh.magSf()[name]).copy(),
        }
    return geometry


@pytest.fixture(scope="module")
def geometry(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, np.ndarray]]:
    case = build_meshed(UNCOUPLED_RIGHT, tmp_path_factory.mktemp("order") / "case", "right")
    return run(case, read_geometry, mesh_region="right")


@pytest.mark.parametrize("patch", ["outer", "interface", "walls"])
@pytest.mark.parametrize("quantity", ["centres", "areas"])
def test_neon_faces_of_a_patch_are_openfoam_s_in_order(
    geometry: dict[str, dict[str, np.ndarray]], patch: str, quantity: str
) -> None:
    faces = geometry[patch]
    foam = faces[f"foam {quantity}"]

    assert_close(
        np.reshape(faces[f"neon {quantity}"], foam.shape),
        foam,
        GEOMETRY_TOL,
        f"coupledBlocks right patch {patch} face {quantity}",
    )


@pytest.mark.parametrize("quantity", ["centres", "areas"])
def test_neon_empty_patch_has_no_faces_as_openfoam_s(
    geometry: dict[str, dict[str, np.ndarray]], quantity: str
) -> None:
    faces = geometry["frontAndBack"]

    assert (faces[f"neon {quantity}"].size, faces[f"foam {quantity}"].size) == (0, 0)


@pytest.mark.parametrize("quantity", ["centres", "volumes"])
def test_neon_cells_are_openfoam_s_in_order(
    geometry: dict[str, dict[str, np.ndarray]], quantity: str
) -> None:
    cells = geometry["cells"]

    assert_close(
        cells[f"neon {quantity}"],
        cells[f"foam {quantity}"],
        GEOMETRY_TOL,
        f"coupledBlocks right cell {quantity}",
    )
