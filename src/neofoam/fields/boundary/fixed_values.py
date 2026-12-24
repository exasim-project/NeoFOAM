# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""OpenFOAM's fixed value conditions: fixedValue, uniformFixedValue, noSlip and fixedMean."""

from typing import Any, Generic, Literal

import neon
import pybFoam as foam
from pydantic import BaseModel, Field

from neofoam.fields.boundary.condition import MixedBoundaryCondition, Value
from neofoam.fields.boundary.patch import BoundaryPatch
from neofoam.fields.boundary.source import Source, T


@MixedBoundaryCondition.register
class FixedValue(BaseModel, Generic[T]):
    """Fixed value on every face, one value per face or uniform.

    Use it to prescribe a field on a patch.

    Example::

        inlet { type mixed; bc_type fixedValue; value uniform 300; }
    """

    model_type: Literal["fixedValue"]
    value: Source[T]

    def evaluate(self, *, patch: BoundaryPatch) -> Value:
        return Value(self.value(patch))


@MixedBoundaryCondition.register
class UniformFixedValue(BaseModel, Generic[T]):
    """Fixed value on every face, uniform in space and possibly a table in time.

    Use it to prescribe a time-varying uniform field on a patch.

    Example::

        inlet { type mixed; bc_type uniformFixedValue; uniformValue table ((0 300) (10 350)); }
    """

    model_type: Literal["uniformFixedValue"]
    uniform_value: Source[T] = Field(alias="uniformValue")

    def evaluate(self, *, patch: BoundaryPatch) -> Value:
        return Value(self.uniform_value(patch))


@MixedBoundaryCondition.register
class NoSlip(BaseModel):
    """Zero velocity on every face of a wall.

    Use it on walls of a velocity field.

    Example::

        walls { type mixed; bc_type noSlip; }
    """

    model_type: Literal["noSlip"]

    def evaluate(self) -> Value:
        return Value(0.0)


@MixedBoundaryCondition.register
class FixedMean(BaseModel, Generic[T]):
    """Fixed value scaled or shifted so that the area average on the patch equals ``meanValue``.

    Use it to prescribe the mean of a field on a patch while keeping its distribution.

    Example::

        outlet { type mixed; bc_type fixedMean; meanValue 20; }
    """

    model_type: Literal["fixedMean"]
    mean_value: Source[T] = Field(alias="meanValue")

    def evaluate(self, *, patch: BoundaryPatch) -> Value:
        target = self.mean_value(patch)
        cells = patch.cell_values
        mean = patch.average(cells)
        target_mag = _mag(target)
        mean_mag = _mag(mean)
        if target_mag > foam.SMALL and mean_mag > 0.5 * target_mag:
            return Value(cells * (target_mag / mean_mag))
        return Value(cells + (target - mean))


def _mag(value: Any) -> float:
    """The magnitude of a number or a ``neon.Vec3``."""
    return float(neon.mag(value) if isinstance(value, neon.Vec3) else abs(value))
