# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""OpenFOAM's ``totalPressure``."""

from typing import Any, Literal

from pydantic import BaseModel

from neofoam.fields.boundary.condition import MixedBoundaryCondition, Value
from neofoam.fields.boundary.patch import (
    KINEMATIC_PRESSURE,
    PRESSURE,
    BoundaryPatch,
    inflow,
    mag_sqr,
)
from neofoam.fields.boundary.source import Source


@MixedBoundaryCondition.register
class TotalPressure(BaseModel):
    """Total pressure ``p0``, reduced by the dynamic pressure on faces with inflow.

    Use it on inlets and outlets with a known total pressure. A pressure in Pa
    uses the density ``rho``. Compressible flow (``psi``, ``gamma``) is not supported.

    Example::

        inlet { type mixed; bc_type totalPressure; p0 uniform 100; }
    """

    model_type: Literal["totalPressure"]
    p0: Source[float]

    def evaluate(self, *, patch: BoundaryPatch, U: Any, phi: Any, rho: Any = None) -> Value:
        dynamic_pressure = 0.5 * mag_sqr(patch.values(U))
        dimensions = patch.dimensions(patch.field)
        if dimensions == PRESSURE and rho is not None:
            dynamic_pressure = dynamic_pressure * patch.values(rho)
        elif dimensions != KINEMATIC_PRESSURE:
            raise ValueError(f"{patch.name}: totalPressure needs m2/s2, or Pa and a density")
        return Value(self.p0(patch) - inflow(patch.values(phi)) * dynamic_pressure)
