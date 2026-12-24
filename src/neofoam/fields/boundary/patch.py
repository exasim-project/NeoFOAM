# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""What a Python boundary condition sees of its patch, on either backend."""

from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Callable, Union

import neon
import pybFoam as foam

from neofoam import neofoam_bindings

Vector = Union[neon.ScalarVector, neon.VectorVector]

inflow = neofoam_bindings.inflow
"""1 on faces with a negative flux, else 0."""

mag_sqr = neofoam_bindings.mag_sqr
"""The squared magnitude of each vector."""

# Dimension exponents: mass, length, time, temperature, amount, current, luminous intensity
VOLUME_FLUX = [0, 3, -1, 0, 0, 0, 0]
MASS_FLUX = [1, 0, -1, 0, 0, 0, 0]
KINEMATIC_PRESSURE = [0, 2, -2, 0, 0, 0, 0]
PRESSURE = [1, -1, -2, 0, 0, 0, 0]


@dataclass(frozen=True)
class BoundaryPatch:
    """One patch of a field: geometry, time and values as NeoN vectors with one entry per face.

    ``evaluate`` receives it as ``patch``. The vectors are copies of the live values, made on
    every access. Those of a NeoN field stay on its executor, those of an OpenFOAM field are on
    the host. They support ``+ - * /`` with vectors and values. The reductions are collective.

    Example::

        speed = patch.values(phi) / patch.area
    """

    mesh: Any
    index: int
    name: str
    field: Any
    case_fields: Path
    declared_dimensions: Callable[[str], Any]

    @classmethod
    def find(
        cls,
        mesh: Any,
        name: str,
        field: Any,
        case_fields: Path,
        declared_dimensions: Callable[[str], Any] = lambda name: None,
    ) -> "BoundaryPatch":
        """The patch ``name`` of ``field``."""
        boundary = mesh.boundary()
        for index in range(boundary.size()):
            if str(boundary[index].name()) == name:
                return cls(mesh, index, name, field, case_fields, declared_dimensions)
        raise ValueError(f"{case_fields}: the mesh has no patch {name}")

    @property
    def executor(self) -> Any:
        """The executor of :attr:`field`; an OpenFOAM field is on the host."""
        return self.field.exec() if hasattr(self.field, "exec") else neon.SerialExecutor()

    @property
    def area(self) -> neon.ScalarVector:
        """The face areas."""
        return neofoam_bindings.patch_area(self.field, self.index)

    @property
    def normal(self) -> neon.VectorVector:
        """The outward unit normals."""
        return neofoam_bindings.patch_normal(self.field, self.index)

    @property
    def time(self) -> float:
        """The current time."""
        return float(self.mesh.time().value())

    def values(self, field: Any) -> Vector:
        """The face values of ``field``."""
        return neofoam_bindings.patch_values(field, self.index)

    @property
    def cell_values(self) -> Vector:
        """The values of :attr:`field` in the cells next to the patch."""
        return neofoam_bindings.patch_cell_values(self.field, self.index)

    def sum(self, values: Vector) -> Any:
        """The sum over the patch, across all processes: a number or a ``neon.Vec3``."""
        return neofoam_bindings.patch_sum(values)

    def average(self, values: Vector) -> Any:
        """The area-weighted average over the patch, across all processes."""
        return self.sum(values * self.area) * (1 / self.sum(self.area))

    def dimensions(self, field: Any) -> list[float]:
        """The dimension exponents of ``field``.

        NeoN stores none: those of a NeoN field are declared where the solver registers it, or
        read from its file in the case.
        """
        if hasattr(field, "dimensions"):
            return list(neofoam_bindings.dimension_exponents(field.dimensions()))
        declared = self.declared_dimensions(field.name)
        if declared is not None:
            return list(declared)
        return _file_dimensions((self.case_fields / field.name).resolve())


@cache
def _file_dimensions(path: Path) -> list[float]:
    """The ``dimensions`` entry of a field file."""
    if not path.is_file():
        raise ValueError(f"{path.name} has no dimensions: NeoN stores none and {path} is missing")
    entries = foam.dictionary.read(str(path))
    return [float(exponent) for exponent in entries.get[str]("dimensions").strip("[] ").split()]
