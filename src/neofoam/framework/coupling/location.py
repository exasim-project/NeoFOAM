# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Where a port sits: :class:`Patch`, :class:`PatchPoints`, :class:`Cells`, :class:`Global`.

A location is its geometry: it resolves it from the region's :class:`MeshGeometry`,
which each solver backend provides. The mappings use it; the coupled instances
never see it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Mapping, Optional, Protocol, Union

import numpy as np


class MeshGeometry(Protocol):
    """The geometry of a region's mesh, as a backend provides it, in mesh order.

    ``face_centres`` / ``cell_centres`` are ``(n, dim)``; ``face_areas`` (``|Sf|``)
    and ``cell_volumes`` are ``(n,)``. A backend that lacks one returns ``None``;
    a mapping that needs it then says so. A backend with mesh points also gives
    ``patch_points(patch)``, ``(n, dim)`` in the order the patch's point data is
    held (:class:`PatchPoints`); it is optional.
    """

    def face_centres(self, patch: str) -> Any: ...

    def face_areas(self, patch: str) -> Any: ...

    def cell_centres(self) -> Any: ...

    def cell_volumes(self) -> Any: ...


@dataclass(frozen=True, eq=False)
class Geometry:
    """A location's points (one row each) and their measures (area or volume); ``None``: unknown.

    ``entities``: the geometry of the location's other entities, by entity: a
    patch's points next to its faces.
    """

    points: Optional[Any] = None
    measures: Optional[Any] = None
    size: Optional[int] = None
    entities: Mapping[str, Geometry] = field(default_factory=dict)

    def of_entity(self, entity: str) -> Geometry:
        """The geometry of the location's ``entity``: one of :attr:`entities`, else this one."""
        return self.entities.get(entity, self)

    @staticmethod
    def of(points: Any, measures: Any) -> Geometry:
        """The geometry of ``points`` and ``measures`` as float arrays, sized by either."""
        points = None if points is None else np.asarray(points, dtype=float)
        measures = None if measures is None else np.asarray(measures, dtype=float)
        sized = points if points is not None else measures
        return Geometry(points, measures, None if sized is None else len(sized))


@dataclass(frozen=True)
class Patch:
    """The faces of the boundary patch ``name``; holds ``FaceData`` and ``PointData``.

    Face data lives at the face centres, point data at the patch's points, as
    :class:`PatchPoints` gives them (from ``MeshGeometry.patch_points``): a
    fluid-structure port sends the traction at the face centres and receives the
    displacement at the points.

    Example::

        coupling(ctx).add(Patch("top"), CoupledHeatFlux())
    """

    name: str
    entities: ClassVar[tuple[str, ...]] = ("face", "point")

    def geometry(self, mesh: MeshGeometry) -> Geometry:
        """The patch's face centres and areas, its points as its ``point`` geometry."""
        faces = Geometry.of(mesh.face_centres(self.name), mesh.face_areas(self.name))
        points = PatchPoints(self.name).geometry(mesh)
        return Geometry(faces.points, faces.measures, faces.size, {"point": points})


@dataclass(frozen=True)
class PatchPoints:
    """The points of the boundary patch ``name``; holds ``PointData``.

    Its points are ``MeshGeometry.patch_points``; without that the location has no
    geometry, and a mapping that needs points says so. Points carry no measure.
    For a port with point data only; :class:`Patch` holds both. Example::

        coupling(ctx).add(PatchPoints("flap"), bc)
    """

    name: str
    entities: ClassVar[tuple[str, ...]] = ("point",)

    def geometry(self, mesh: MeshGeometry) -> Geometry:
        """The patch's points; unknown for a mesh without ``patch_points``."""
        patch_points = getattr(mesh, "patch_points", None)
        return Geometry.of(None if patch_points is None else patch_points(self.name), None)


@dataclass(frozen=True)
class Cells:
    """Every cell of the region; holds ``CellData``. ``name`` names its port.

    Example::

        coupling(ctx).add(Cells(), CoupledHeatSource())
    """

    name: str = "cells"
    entities: ClassVar[tuple[str, ...]] = ("cell",)

    def geometry(self, mesh: MeshGeometry) -> Geometry:
        """The cell centres and volumes."""
        return Geometry.of(mesh.cell_centres(), mesh.cell_volumes())


@dataclass(frozen=True)
class Global:
    """One value per field, no geometry: holds ``ValueData``, or ``ProbeData`` of a probe.

    Example::

        coupling(ctx).add(Global("controller"), Thermostat())
    """

    name: str
    entities: ClassVar[tuple[str, ...]] = ("value", "probe")

    def geometry(self, mesh: MeshGeometry) -> Geometry:
        """One entity without points."""
        return Geometry(size=1)


Location = Union[Patch, PatchPoints, Cells, Global]
