# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""OpenFOAM's ``zeroGradient`` and ``fixedGradient``."""

from typing import Generic, Literal

from pydantic import BaseModel

from neofoam.fields.boundary.condition import Gradient, MixedBoundaryCondition
from neofoam.fields.boundary.patch import BoundaryPatch
from neofoam.fields.boundary.source import Source, T


@MixedBoundaryCondition.register
class ZeroGradient(BaseModel):
    """Zero normal gradient on the patch.

    Use it on outlets and adiabatic walls.

    Example::

        walls { type mixed; bc_type zeroGradient; }
    """

    model_type: Literal["zeroGradient"]

    def evaluate(self) -> Gradient:
        return Gradient(0.0)


@MixedBoundaryCondition.register
class FixedGradient(BaseModel, Generic[T]):
    """Prescribed outward normal gradient on the patch.

    Use it for a known flux into or out of the domain. ``gradient`` is the gradient per face or
    uniform, in field units per metre.

    Example::

        walls { type mixed; bc_type fixedGradient; gradient uniform 100; }
    """

    model_type: Literal["fixedGradient"]
    gradient: Source[T]

    def evaluate(self, *, patch: BoundaryPatch) -> Gradient:
        return Gradient(self.gradient(patch))
