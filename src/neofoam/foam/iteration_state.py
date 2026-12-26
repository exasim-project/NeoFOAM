# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The iteration state handlers of OpenFOAM fields and meshes, registered at import."""

from typing import Any, Optional

import pybFoam as pyf

from neofoam.framework.coupling import register_state_handler

# neither handler saves old times: OpenFOAM keeps them unchanged within one time
# index, and a snapshot never outlives its time step.
# copy-construct: an unregistered deep copy, so the mesh's objectRegistry keeps
# the region's field under its name; == (forced assignment) also restores the
# fixedValue patches, which = leaves as they are
_FIELDS = (
    pyf.volScalarField,
    pyf.volVectorField,
    pyf.volTensorField,
    pyf.volSymmTensorField,
    pyf.surfaceScalarField,
    pyf.surfaceVectorField,
    pyf.surfaceTensorField,
    pyf.surfaceSymmTensorField,
    # a motion solver's pointDisplacement
    pyf.pointScalarField,
    pyf.pointVectorField,
)


def _restore_field(field: Any, saved: Any) -> None:
    """Write ``saved`` back into ``field``, its boundary values included."""
    field == saved  # noqa: B015 (OpenFOAM's forced assignment, not a comparison)


for _kind in _FIELDS:
    register_state_handler(_kind, _kind, _restore_field)


def _save_points(mesh: Any) -> Optional[Any]:
    """A copy of the points of a mesh that moves; ``None`` for a static one."""
    if mesh.dynamic() or mesh.moving():
        return pyf.vectorField(mesh.points())
    return None


def _restore_points(mesh: Any, points: Optional[Any]) -> None:
    """Move the mesh back; the geometry follows, the old-time geometry is kept."""
    if points is not None:
        mesh.movePoints(points)


# also a dynamicFvMesh, a subclass
register_state_handler(pyf.fvMesh, _save_points, _restore_points)
