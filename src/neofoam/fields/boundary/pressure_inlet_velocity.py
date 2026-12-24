# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""OpenFOAM's ``pressureInletVelocity``."""

from typing import Any, ClassVar, Literal

from pydantic import BaseModel

from neofoam.fields.boundary.condition import MixedBoundaryCondition, Value
from neofoam.fields.boundary.patch import MASS_FLUX, VOLUME_FLUX, BoundaryPatch


@MixedBoundaryCondition.register
class PressureInletVelocity(BaseModel):
    """Velocity normal to the inlet faces, from the volume or mass flux ``phi``.

    Use it on a vector field at pressure inlets. ``phi`` is the volume or mass flux; a mass flux
    needs ``rho``.

    Example::

        inlet { type mixed; bc_type pressureInletVelocity; phi rhoPhi; }
    """

    assignable: ClassVar[bool] = True

    model_type: Literal["pressureInletVelocity"]

    def evaluate(self, *, patch: BoundaryPatch, phi: Any, rho: Any = None) -> Value:
        dimensions = patch.dimensions(phi)
        if dimensions == VOLUME_FLUX:
            speed = patch.values(phi) / patch.area
        elif dimensions == MASS_FLUX:
            if rho is None:
                raise ValueError(f"{patch.name}: a mass flux phi needs a density rho")
            speed = patch.values(phi) / (patch.values(rho) * patch.area)
        else:
            raise ValueError(
                f"{patch.name}: phi has dimensions {dimensions}, not a volume or mass flux"
            )
        return Value(patch.normal * speed)
