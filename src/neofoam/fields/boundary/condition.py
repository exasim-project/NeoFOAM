# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The plugin family of the Python boundary conditions and what they return."""

from dataclasses import dataclass
from typing import Any, ClassVar, Union, get_type_hints

import neon
from pydantic import BaseModel

from neofoam.core.plugin_system import PluginSystem

Scalars = Union[float, list[float], neon.ScalarVector]
Values = Union[Scalars, neon.Vec3, neon.VectorVector]


@dataclass(frozen=True)
class Value:
    """Return type of a condition that fixes the value on every face.

    The value is uniform or has one entry per face, as a NeoN vector on the executor of the field
    or as a list.

    Example::

        def evaluate(self, *, patch: BoundaryPatch) -> Value:
            return Value(self.value(patch))
    """

    fixes_value: ClassVar[bool] = True

    value: Values

    @property
    def coefficients(self) -> tuple[Values, Values, Scalars]:
        """The value, the gradient and the fraction of the value."""
        return self.value, 0.0, 1.0


@dataclass(frozen=True)
class Gradient:
    """Return type of a condition that fixes the outward normal gradient on every face.

    Example::

        def evaluate(self) -> Gradient:
            return Gradient(0.0)
    """

    fixes_value: ClassVar[bool] = False

    gradient: Values

    @property
    def coefficients(self) -> tuple[Values, Values, Scalars]:
        """The value, the gradient and the fraction of the value."""
        return 0.0, self.gradient, 0.0


@dataclass(frozen=True)
class Mixed:
    """Return type of a blend of a fixed value (fraction 1) and a fixed gradient (fraction 0).

    The fraction is always scalar.

    Example::

        def evaluate(self, *, patch: BoundaryPatch, phi: Any) -> Mixed:
            return Mixed(value=350.0, gradient=0.0, fraction=inflow(patch.values(phi)))
    """

    fixes_value: ClassVar[bool] = True

    value: Values
    gradient: Values
    fraction: Scalars

    @property
    def coefficients(self) -> tuple[Values, Values, Scalars]:
        """The value, the gradient and the fraction of the value."""
        return self.value, self.gradient, self.fraction


def assignable(condition: Any) -> bool:
    """Whether the pressure equation may change the velocity on the patch, as in OpenFOAM.

    True for a :class:`Gradient`, and for a condition that declares ``assignable = True``.
    """
    return getattr(condition, "assignable", not return_type(condition).fixes_value)


def return_type(condition: Any) -> Any:
    """The declared return type of ``evaluate``, which tells the solver what the patch does."""
    kind = get_type_hints(condition.evaluate).get("return")
    if kind not in (Value, Gradient, Mixed):
        name = type(condition).__name__
        raise TypeError(f"{name}.evaluate must declare '-> Value', '-> Gradient' or '-> Mixed'")
    return kind


@PluginSystem.register(discriminator_variable="plugin", discriminator="model_type")
class MixedBoundaryCondition(BaseModel):
    """Plugin family of the Python boundary conditions; register a class to add one.

    The case selects it with ``type mixed; bc_type <model_type>;``. The attributes are the other
    patch entries. ``evaluate`` gets its parameters by name from the live context on every
    evaluation: fields, or models when annotated ``Annotated[T, "models"]``. A patch entry of the
    same name selects another one (``phi rhoPhi;``). A parameter with a default is optional.
    The return type, :class:`Value`, :class:`Gradient` or :class:`Mixed`, tells the solver whether
    the patch fixes the value. A velocity that follows the flux although it is a ``Value`` or
    ``Mixed`` declares ``assignable: ClassVar[bool] = True``. ``patch`` is the
    :class:`~neofoam.fields.boundary.patch.BoundaryPatch`. A condition for scalar and vector fields
    is generic in the value type, see :class:`~neofoam.fields.boundary.source.Source`.

    Example::

        @MixedBoundaryCondition.register
        class Outflow(BaseModel):
            model_type: Literal["outflow"]
            backflow: float

            def evaluate(self, *, patch: BoundaryPatch, phi: Any) -> Mixed:
                return Mixed(self.backflow, 0.0, inflow(patch.values(phi)))
    """
