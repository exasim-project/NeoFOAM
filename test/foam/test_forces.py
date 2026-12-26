# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Spec for the wall traction of a flow (``neofoam.foam.forces.wall_traction``) and the patch
points of an OpenFOAM mesh (``FoamGeometry.patch_points``).

**Integration, real OpenFOAM.** The FSI test case ``_templates.fluid.FSI_WALL``
(region ``fluid``, the unit square in 4 x 4 cells) holds the simple shear
``U = (y, 0, 0)``: shear rate 1, ``bottom`` no-slip (a moving wall at rest)
and ``top`` at (1, 0, 0), so the Gauss gradient is exact at every patch; ``p`` is
uniform 2. With ``rho`` 2 and ``nu_eff`` 0.1 the traction ``rho (p n - nu_eff
devTwoSymm(grad U) n)`` on the bottom (n = -y) is (0.2, -4, 0): the flow drags the wall
along x and the pressure pushes it out of the fluid; on the top (n = +y) (-0.2, 4, 0),
and on the sides (n = -+x) (-+4, +-0.2, 0). Exact to round-off of the peak: ``ROUND_OFF``
(a few operations on values of order 1); the points are blockMesh's, of the unit square.
"""

from __future__ import annotations

from typing import Any, Iterator

import numpy as np
import pybFoam as pyf
import pytest
from _compare import assert_close
from _helpers import run, tool
from _templates.fluid import FSI_WALL

from neofoam.foam.coupling import FoamGeometry
from neofoam.foam.forces import wall_traction

RHO, NU_EFF, P = 2.0, 0.1, 2.0
ROUND_OFF = 1e-12


@pytest.fixture(scope="module")
def region(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:
    """Region ``fluid``'s mesh and its ``U`` and ``p``, of a meshed copy of the case."""
    case = tmp_path_factory.mktemp("forces") / "fsiWall"
    # the fluid of the FSI test case, read without its coupling
    run(FSI_WALL.build_at(case), tool("blockMesh", "-region", "fluid"))
    time = pyf.Time(str(case), ".")
    io = pyf.IOobject("fluid", time.timeName(), time, pyf.IOobject.MUST_READ)
    mesh = pyf.dynamicFvMesh.New(io)
    U = pyf.volVectorField.read_field(mesh, "U")
    p = pyf.volScalarField.read_field(mesh, "p")
    yield {"time": time, "mesh": mesh, "U": U, "p": p}


@pytest.mark.parametrize(
    ("patch", "traction"),
    [("bottom", (0.2, -4.0, 0.0)), ("top", (-0.2, 4.0, 0.0))],
)
def test_wall_traction_of_a_simple_shear_is_pressure_and_shear_stress(
    region: dict[str, Any], patch: str, traction: tuple[float, float, float]
) -> None:
    computed = wall_traction(region["U"], region["p"], RHO, patch, NU_EFF)

    assert computed.shape == (4, 3)
    assert_close(computed, np.tile(traction, (4, 1)), ROUND_OFF, f"traction on {patch}")


def test_wall_traction_on_both_sides_points_out_of_the_fluid(region: dict[str, Any]) -> None:
    computed = wall_traction(region["U"], region["p"], RHO, "sides", NU_EFF)
    x = np.asarray(region["mesh"].Cf()["sides"])[:, 0]
    sign = np.where(np.isclose(x, 1.0), 1.0, -1.0)  # n = +x at x = 1, -x at x = 0

    expected = np.stack([sign * RHO * P, -sign * RHO * NU_EFF, np.zeros(8)], axis=1)
    assert_close(computed, expected, ROUND_OFF, "traction on the sides")


def test_wall_traction_takes_the_effective_viscosity_per_face(region: dict[str, Any]) -> None:
    nu_eff = np.array([0.0, 0.1, 0.2, 0.3])

    computed = wall_traction(region["U"], region["p"], RHO, "bottom", nu_eff)

    expected = np.stack([RHO * nu_eff, np.full(4, -RHO * P), np.zeros(4)], axis=1)
    assert_close(computed, expected, ROUND_OFF, "traction on the bottom, nu_eff per face")


def test_wall_traction_of_an_unknown_patch_raises(region: dict[str, Any]) -> None:
    with pytest.raises(KeyError, match="the mesh has no patch 'nowhere'"):
        wall_traction(region["U"], region["p"], RHO, "nowhere", NU_EFF)


def test_foam_geometry_gives_the_points_of_a_patch_in_patch_order(
    region: dict[str, Any],
) -> None:
    mesh = region["mesh"]
    points = FoamGeometry(mesh).patch_points("bottom")
    boundary = mesh.boundaryMesh()
    bottom = boundary[boundary.findPatchID(pyf.Word("bottom"))]

    assert points.shape == (10, 3)  # 5 points along x, in both planes
    np.testing.assert_array_equal(points, np.asarray(mesh.points())[bottom.meshPoints()])
    expected_x = np.repeat([0.0, 0.25, 0.5, 0.75, 1.0], 2)
    assert_close(np.sort(points[:, 0]), expected_x, ROUND_OFF, "bottom points' x")
    np.testing.assert_array_equal(points[:, 1], 0.0)


def test_foam_geometry_patch_points_of_an_unknown_patch_raise(region: dict[str, Any]) -> None:
    with pytest.raises(KeyError, match="the mesh has no patch 'nowhere'"):
        FoamGeometry(region["mesh"]).patch_points("nowhere")
