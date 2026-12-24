# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""OpenFOAM's ``inletOutlet``."""

from typing import Any, ClassVar, Generic, Literal

from pydantic import BaseModel, Field

from neofoam.fields.boundary.condition import Mixed, MixedBoundaryCondition
from neofoam.fields.boundary.patch import BoundaryPatch, inflow
from neofoam.fields.boundary.source import Source, T


@MixedBoundaryCondition.register
class InletOutlet(BaseModel, Generic[T]):
    """Fixed value on faces with inflow, zero gradient on the others.

    Use it on outlets with possible backflow. ``phi`` is the volume or mass flux.

    Example::

        outlet { type mixed; bc_type inletOutlet; phi rhoPhi; inletValue uniform 300; }
    """

    assignable: ClassVar[bool] = True

    model_type: Literal["inletOutlet"]
    inlet_value: Source[T] = Field(alias="inletValue")

    def evaluate(self, *, patch: BoundaryPatch, phi: Any) -> Mixed:
        return Mixed(self.inlet_value(patch), 0.0, inflow(patch.values(phi)))
