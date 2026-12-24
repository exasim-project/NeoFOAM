# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""OpenFOAM's ``outletInlet``."""

from typing import Any, Generic, Literal

from pydantic import BaseModel, Field

from neofoam.fields.boundary.condition import Mixed, MixedBoundaryCondition
from neofoam.fields.boundary.patch import BoundaryPatch, inflow
from neofoam.fields.boundary.source import Source, T


@MixedBoundaryCondition.register
class OutletInlet(BaseModel, Generic[T]):
    """Fixed value on faces with outflow, zero gradient on the others.

    The opposite switch of ``inletOutlet``: use it on inlets with possible backflow, where the
    outflow faces take the ``outletValue``. ``phi`` is the volume or mass flux.

    Example::

        inlet { type mixed; bc_type outletInlet; outletValue uniform 300; }
    """

    model_type: Literal["outletInlet"]
    outlet_value: Source[T] = Field(alias="outletValue")

    def evaluate(self, *, patch: BoundaryPatch, phi: Any) -> Mixed:
        outflow = 1.0 - inflow(patch.values(phi))
        return Mixed(self.outlet_value(patch), 0.0, outflow)
