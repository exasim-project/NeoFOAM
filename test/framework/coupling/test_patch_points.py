# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Point data on a patch: ``PatchPoints`` and the points of a ``Patch`` (fluid-structure).

A fluid sends its traction at a patch's face centres and receives a solid's
displacement at the patch's points, on one port: a ``FaceData`` and a
``PointData`` stream. ``fluid.flap``'s two faces sit at x = 0.5 and 2.5, its three
points at x = 0, 1 and 3 (``MeshGeometry.patch_points``); the solid's port has
four "faces" (its dofs) at x = 3, 2, 1 and 0. Nearest-neighbour mapping must
take each stream's own points: a mapping on the face centres would hand the
fluid two rows, not three, or the wrong ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest
from framework.coupling.regions import FakeGeometry, contexts, run, solve

from neofoam.framework.context import Context
from neofoam.framework.coupling import (
    Array,
    Cells,
    Exchange,
    FaceData,
    Geometry,
    NearestNeighborMapping,
    Patch,
    PatchPoints,
    PointData,
    coupled,
    coupling,
)
from neofoam.framework.coupling.strategies.mapping import IdentityMapping, RBFMapping


class Traction(FaceData):
    """The fluid's traction at its face centres."""

    traction: Array


class Displacement(PointData):
    """The displacement the fluid receives at its patch points."""

    D: Array


class SolidDisplacement(FaceData):
    """The solid's displacement at its dofs, its port's "faces"; paired with ``Displacement``."""

    D: Array


FACES = np.array([[0.5], [2.5]])
POINTS = np.array([[0.0], [1.0], [3.0]])
DOFS = np.array([[3.0], [2.0], [1.0], [0.0]])


@dataclass
class PointGeometry(FakeGeometry):
    """A fake geometry with patch points."""

    points: dict[str, Any] = field(default_factory=dict)

    def patch_points(self, patch: str) -> Any:
        return self.points.get(patch)


@coupled
class _Fluid:
    """The fluid's port: sends a traction per face, keeps the displacements it receives."""

    def __init__(self) -> None:
        self.received: list[Any] = []

    @coupled.sends
    def send(self) -> Traction:
        return Traction(traction=[[10.0], [20.0]])

    @coupled.receives
    def receive(self, data: Displacement) -> None:
        self.received.append(data.D)


@coupled
class _Solid:
    """The solid's port: sends its dofs' x as displacement, keeps the tractions it receives."""

    def __init__(self) -> None:
        self.received: list[Any] = []

    @coupled.sends
    def send(self) -> SolidDisplacement:
        return SolidDisplacement(D=DOFS * 100.0)  # the dof's x, scaled

    @coupled.receives
    def receive(self, data: Traction) -> None:
        self.received.append(data.traction)


def _geometry() -> PointGeometry:
    """The fluid's ``flap``: two faces, three points."""
    return PointGeometry(
        centres={"flap": FACES}, areas={"flap": np.ones(2)}, points={"flap": POINTS}
    )


def test_patch_points_are_the_mesh_s_patch_points_without_measures() -> None:
    geometry = PatchPoints("flap").geometry(_geometry())

    np.testing.assert_array_equal(geometry.points, POINTS)
    assert (geometry.measures, geometry.size) == (None, 3)


def test_patch_points_hold_point_data() -> None:
    assert PatchPoints("flap").entities == ("point",)


def test_patch_points_of_a_mesh_without_patch_points_are_unknown() -> None:
    geometry = PatchPoints("flap").geometry(FakeGeometry(centres={"flap": FACES}))

    assert (geometry.points, geometry.size) == (None, None)


def test_a_patch_gives_its_faces_the_face_centres_and_areas() -> None:
    geometry = Patch("flap").geometry(_geometry())

    np.testing.assert_array_equal(geometry.of_entity("face").points, FACES)
    np.testing.assert_array_equal(geometry.of_entity("face").measures, np.ones(2))


def test_a_patch_gives_its_points_the_patch_points() -> None:
    geometry = Patch("flap").geometry(_geometry())

    np.testing.assert_array_equal(geometry.of_entity("point").points, POINTS)
    assert geometry.of_entity("point").size == 3


def test_a_patch_holds_face_and_point_data() -> None:
    assert Patch("flap").entities == ("face", "point")


def test_a_geometry_without_other_entities_is_its_own_for_every_entity() -> None:
    geometry = Geometry.of(FACES, None)

    assert geometry.of_entity("point") is geometry


def test_point_data_does_not_live_on_the_cells() -> None:
    @coupled
    class _OnCells:
        @coupled.receives
        def receive(self, data: Displacement) -> None:
            raise NotImplementedError

    ctx = contexts(["a", "b"], [Exchange("x", (("a", "cells"), ("b", "p")))])["a"]
    with pytest.raises(TypeError, match="Displacement is PointData, which does not live on"):
        coupling(ctx).add(Cells(), _OnCells())


@pytest.mark.parametrize(
    ("mapping", "kinds"),
    [
        (NearestNeighborMapping, {("face", "point"), ("point", "face"), ("point", "point")}),
        (RBFMapping, {("face", "point"), ("point", "face"), ("point", "point")}),
        (IdentityMapping, {("point", "point")}),
    ],
)
def test_point_cloud_mappings_map_between_faces_and_points(mapping: Any, kinds: Any) -> None:
    assert kinds <= set(mapping.kinds)


def _fsi(mapping: Any = None) -> tuple[dict[str, Context], _Fluid, _Solid]:
    """The fluid and solid regions coupled on ``flap``, and their ports."""
    exchange = Exchange(
        "fsi", (("fluid", "flap"), ("solid", "flap")), mapping or NearestNeighborMapping()
    )
    regions = contexts(["fluid", "solid"], [exchange], max_iterations=1)
    fluid, solid = _Fluid(), _Solid()
    regions["fluid"].models["coupling"].geometry = _geometry()
    regions["solid"].models["coupling"].geometry = FakeGeometry(centres={"flap": DOFS})
    coupling(regions["fluid"]).add(Patch("flap"), fluid)
    coupling(regions["solid"]).add(Patch("flap"), solid)
    return regions, fluid, solid


def _run(regions: dict[str, Context]) -> None:
    """Run the regions' one coupled step."""
    run({name: (ctx, [solve("x", lambda ctx: None)]) for name, ctx in regions.items()})


def test_a_port_receives_point_data_at_its_points() -> None:
    regions, fluid, _solid = _fsi()

    _run(regions)

    # the fluid's points x = 0, 1, 3 take the solid's dofs at x = 0, 1, 3
    np.testing.assert_array_equal(fluid.received[-1], [[0.0], [100.0], [300.0]])


def test_a_port_sends_face_data_at_its_faces() -> None:
    regions, _fluid, solid = _fsi()

    _run(regions)

    # the solid's dofs x = 3, 2, 1, 0 take the faces at x = 2.5, 2.5, 0.5, 0.5
    np.testing.assert_array_equal(solid.received[-1], [[20.0], [20.0], [10.0], [10.0]])


def test_point_data_without_patch_points_cannot_be_mapped() -> None:
    regions, _fluid, _solid = _fsi()
    regions["fluid"].models["coupling"].geometry = FakeGeometry(centres={"flap": FACES})

    with pytest.raises(ValueError, match="the receiving port has none"):
        _run(regions)
