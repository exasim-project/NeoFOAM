# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The closed-domain pressure reference: its ``fvSolution`` entries and its resolved value.

:class:`PressureReferenceConfig` reads the entries ``Foam::setRefCell`` takes from an
algorithm block. :class:`PressureReference` is runtime-computed data: ``setRefCell``
resolves those entries against the live mesh once at initialisation, so it is a plain
frozen dataclass injected by name out of ``ctx.models``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from pydantic import field_validator

from neofoam.io import OF, BaseConfig, IOStrategy, Label, to_foam

__all__ = ["PressureReference", "PressureReferenceConfig"]


@IOStrategy(OF("system/fvSolution", subdict="PIMPLE"))
class PressureReferenceConfig(BaseConfig):
    """The ``{p,p_rgh}Ref{Cell,Point,Value}`` entries of an algorithm block, each optional.

    Load it from the block the run uses (``subdict=("PISO",)``) and hand
    :meth:`as_foam_dict` to ``pyf.setRefCell``. An absent ``RefValue`` stays absent, so
    ``setRefCell`` still fails on a closed domain that sets a cell but no value.
    Immutable once loaded.

    Example::

        ref = PressureReferenceConfig.load(subdict=("PIMPLE",))
        cell, value = pyf.setRefCell(p, ref.as_foam_dict())
    """

    pRefCell: Optional[Label] = None
    pRefPoint: Optional[list[float]] = None
    pRefValue: Optional[float] = None
    p_rghRefCell: Optional[Label] = None
    p_rghRefPoint: Optional[list[float]] = None
    p_rghRefValue: Optional[float] = None

    @field_validator("pRefPoint", "p_rghRefPoint", mode="before")
    @classmethod
    def _parse_point(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [float(p) for p in value.strip().strip("()").split()]
        return value

    def has(self, field_name: str) -> bool:
        """Whether the block places a reference for ``field_name`` (a cell or a point)."""
        return any(
            getattr(self, f"{field_name}Ref{kind}") is not None for kind in ("Cell", "Point")
        )

    def as_foam_dict(self) -> Any:
        """The set entries as a new ``pybFoam.dictionary``, at full precision."""
        return to_foam(self.model_dump(exclude_none=True))


@dataclass(frozen=True)
class PressureReference:
    """Where and to what the pressure level is pinned on a closed domain."""

    #: ``pRefCell``; negative on a rank that does not own it and on an open domain.
    cell: int
    value: float
    #: Whether the boundary conditions leave the pressure level undetermined.
    needs_ref: bool
