# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Value entries of a boundary condition: uniform, one value per face, or a table in time."""

import json
import re
from bisect import bisect_right
from typing import Any, Generic, TypeVar, Union

import neon
from pydantic import BaseModel, PrivateAttr, RootModel, model_validator

from neofoam.fields.boundary.patch import BoundaryPatch, Vector

Vec3 = tuple[float, float, float]
T = TypeVar("T", float, Vec3)


class PerFace(BaseModel, Generic[T]):
    """One value per patch face."""

    values: list[T]


class Table(BaseModel, Generic[T]):
    """Values at increasing times."""

    times: list[float]
    values: list[T]


class Source(RootModel[Union[T, PerFace[T], Table[T]]], Generic[T]):
    """A value entry as OpenFOAM writes it; call it with the patch to get the current value.

    ``T`` is ``float`` or ``Vec3``, so a vector in a scalar field is rejected on reading. Reads
    ``300``, ``uniform 300``, ``constant 300``, ``nonuniform List<scalar> 2(300 310)`` and
    ``table ((0 300) (10 350))``. A table is linear in time and constant outside its range.

    Example::

        class FixedValue(BaseModel, Generic[T]):
            value: Source[T]

        FixedValue[float].model_validate({"value": "uniform 300"}).value(patch)
    """

    _per_face: Union[Vector, None] = PrivateAttr(None)

    @model_validator(mode="before")
    @classmethod
    def read(cls, entry: Any) -> Any:
        """Accept the text of an OpenFOAM entry."""
        return _parse(entry) if isinstance(entry, str) else entry

    def __call__(self, patch: BoundaryPatch) -> Any:
        """The value now: a number or ``neon.Vec3``, or a NeoN vector with one value per face."""
        if isinstance(self.root, PerFace):
            if self._per_face is None:
                self._per_face = _vector(self.root.values, patch.executor)
            return self._per_face
        if isinstance(self.root, Table):
            return _interpolate(self.root, patch.time)
        return _value(self.root)


def _value(value: Any) -> Any:
    """A vector as ``neon.Vec3``, a number as it is."""
    return neon.Vec3(*value) if isinstance(value, tuple) else value


def _vector(values: list[Any], executor: Any) -> Vector:
    """The values as a NeoN vector on ``executor``."""
    kind = neon.VectorVector if isinstance(values[0], tuple) else neon.ScalarVector
    return kind(executor, [_value(value) for value in values])


def _interpolate(table: Table[Any], time: float) -> Any:
    """The value of the table at ``time``."""
    values = [_value(value) for value in table.values]
    upper = bisect_right(table.times, time)
    if upper == 0:
        return values[0]
    if upper == len(values):
        return values[-1]
    start, end = table.times[upper - 1 : upper + 1]
    return values[upper - 1] + (values[upper] - values[upper - 1]) * (
        (time - start) / (end - start)
    )


def _parse(text: str) -> Any:
    """Turn the text of an entry into the data :class:`Source` validates."""
    keyword, _, rest = text.strip().partition(" ")
    if keyword == "table":
        rows = _numbers(rest)
        return {"times": [row[0] for row in rows], "values": [row[1] for row in rows]}
    if keyword == "nonuniform":
        return {"values": _numbers(rest[rest.index("(") :])}
    return _numbers(rest if keyword in ("uniform", "constant") else text)


def _numbers(text: str) -> Any:
    """A number, or nested lists of numbers for ``(...)``."""
    tokens = ",".join(re.findall(r"[()]|[^\s()]+", text))
    return json.loads(re.sub(r",?\)", "]", tokens).replace("(,", "[").replace("(", "["))
