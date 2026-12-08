# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The ``field`` step, which defines or updates a field of a case, and its values.

``field`` reads the case's mesh in-process (one ``pyf.Time`` plus ``fvMesh``), when there is
one, for the cell count, the patch names and the cell centres a callable value reads, then
writes the field file through :class:`~neofoam.io.DictFile`. :func:`set_regions` builds a
callable value from the setFields selectors (:class:`~neofoam.postprocess.Box`,
:class:`~neofoam.postprocess.Sphere`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal, Optional, Union

import numpy as np
import pybFoam as pyf
from pydantic import BaseModel, PrivateAttr

from neofoam.fields.value_types import NonUniform, to_nonuniform_literal, to_uniform_literal
from neofoam.io import DictFile
from neofoam.io.strategies.openfoam_strategy import foam_header
from neofoam.postprocess.nodes.selectors import Selector
from neofoam.postprocess.sources.geometry import CellGeometry
from neofoam.tooling.casebuild.pipeline import CaseDir, Step
from neofoam.tooling.casebuild.reader import _case_environment
from neofoam.tooling.casebuild.steps import _require_no_macro, write

#: Whether a field holds a value per cell (``vol*Field``) or per face (``surface*Field``).
FieldKind = Literal["volume", "surface"]

#: The ``kind`` of a ``volScalarField`` / ``volVectorField``, :func:`field`'s default.
VOLUME: FieldKind = "volume"

#: The ``kind`` of a ``surfaceScalarField`` / ``surfaceVectorField``, e.g. a flux ``phi``.
SURFACE: FieldKind = "surface"

#: One value per cell (or internal face), or what computes them from the mesh.
CellValues = Union["np.ndarray[Any, Any]", Callable[[pyf.fvMesh], "np.ndarray[Any, Any]"]]

#: A uniform value: a scalar or a 3-vector.
UniformValue = Union[float, tuple[float, float, float]]


@dataclass(frozen=True)
class Dim:
    """OpenFOAM dimensions: the exponents of ``[M, L, T, Θ, N, I, J]``.

    Pass one to :func:`field` as ``dimensions=``; a plain sequence of seven integers works
    too::

        field("T", dimensions=Dim.TEMPERATURE, internal=300.0)
        Dim(length=2, time=-2)  # kinematic pressure, Dim.PRESSURE_KINEMATIC
    """

    mass: int = 0
    length: int = 0
    time: int = 0
    temperature: int = 0
    moles: int = 0
    current: int = 0
    luminous: int = 0

    NONE: ClassVar[Dim]
    VELOCITY: ClassVar[Dim]
    PRESSURE_KINEMATIC: ClassVar[Dim]
    TEMPERATURE: ClassVar[Dim]

    @property
    def exponents(self) -> list[int]:
        """The exponents in OpenFOAM's order ``[M, L, T, Θ, N, I, J]``."""
        return [
            self.mass,
            self.length,
            self.time,
            self.temperature,
            self.moles,
            self.current,
            self.luminous,
        ]


Dim.NONE = Dim()
Dim.VELOCITY = Dim(length=1, time=-1)
Dim.PRESSURE_KINEMATIC = Dim(length=2, time=-2)
Dim.TEMPERATURE = Dim(temperature=1)


class AllPatches:
    """The type of :data:`ALL_PATCHES`, the ``bc`` key for every patch of the mesh."""

    def __repr__(self) -> str:
        return "ALL_PATCHES"


#: The ``bc`` key for every patch of the mesh; a patch named next to it wins. It is
#: expanded to the patch names when written, so no regex key lands in the file.
ALL_PATCHES = AllPatches()


def field(
    name: str,
    *,
    internal: Union[UniformValue, CellValues, None] = None,
    bc: Optional[Mapping[Union[str, AllPatches], BaseModel]] = None,
    dimensions: Union[Dim, Sequence[int], None] = None,
    time: float = 0.0,
    kind: FieldKind = VOLUME,
) -> Step:
    """Define the field *name*, or update the one the case holds, at *time*.

    A missing ``<time>/<name>`` is defined: it needs *dimensions* and *internal*, and its
    class (``volScalarField`` / ``volVectorField``, or ``surface…`` for ``kind=SURFACE``)
    follows the value. An existing file changes only in what is named: *bc* merges into its
    ``boundaryField``, each named patch replaced whole and every other patch kept; on a
    meshed case a name the mesh lacks raises ``ValueError``. *internal*
    is a uniform scalar or 3-vector, an array of one value per cell (per internal face for
    ``SURFACE``), or a callable of the ``fvMesh`` returning one (see :func:`set_regions`). BC
    values are constants or :func:`set_regions`. Constants, arrays and named patches need no
    mesh (an array is checked against the cell or face count only when there is one); a
    callable *internal*, :data:`ALL_PATCHES` and a :func:`set_regions` BC value read it, so
    such a step comes after the meshing step::

        from_template(src) | block_mesh(box(n=(20, 10, 1), dims=(1.0, 0.5, 0.1))) | field(
            "T", dimensions=Dim.TEMPERATURE, internal=300.0,
            bc={ALL_PATCHES: ZeroGradientBC(), "inlet": FixedValueBC(value=350.0)},
        )

    Values are written at the ``writePrecision`` of the case's ``controlDict``, or at
    OpenFOAM's default of 6 significant digits without one.
    """

    def step(case: CaseDir) -> None:
        with _case_mesh(case) as (run_time, mesh):
            path = case.path / _time_name(run_time, time) / name
            value = None if internal is None else _internal_value(internal, mesh, name, kind)
            if not path.is_file():
                _define(case, path, value, dimensions, kind)
            _require_no_macro(path)
            entries = DictFile(path)
            if dimensions is not None:
                entries.set("dimensions", _dimensions_literal(dimensions))
            if value is not None:
                entries.set("internalField", _value_literal(value))
            for patch, condition in _patch_conditions(bc or {}, mesh, name).items():
                entries.set(("boundaryField", patch), condition)
            entries.write()

    return step


class RegionValues(NonUniform):
    """What :func:`set_regions` returns: a default value, then each region's value."""

    _default: UniformValue = PrivateAttr()
    _regions: tuple[tuple[Selector, UniformValue], ...] = PrivateAttr()

    def __init__(
        self, default: UniformValue, regions: tuple[tuple[Selector, UniformValue], ...]
    ) -> None:
        # Being a NonUniform lets it pass a BC model's value validation as it is; field()
        # replaces it by the values on the patch's faces before writing.
        super().__init__(nonuniform=[])
        self._default = default
        self._regions = regions

    def at(self, positions: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """The value at each of *positions*, shape ``(n, 3)``."""
        result = np.full((len(positions), *np.shape(self._default)), self._default, dtype=float)
        for selector, value in self._regions:
            # a selector answers with the kernels' 0/1 labels; indexing wants booleans.
            result[np.asarray(selector.select(positions)).astype(bool)] = value
        return result

    def __call__(self, mesh: pyf.fvMesh) -> np.ndarray[Any, Any]:
        return self.at(CellGeometry(mesh).positions())


def set_regions(default: UniformValue, *regions: tuple[Selector, UniformValue]) -> RegionValues:
    """A value for :func:`field` by region: *default*, then each region's value.

    Each region is a setFields selector (``Box``, ``Sphere``, combined with ``&``, ``|``,
    ``~``) and the value of the cells whose centres it holds; a later region wins. As a BC
    ``value`` it is evaluated on the centres of the patch's faces instead::

        field("alpha.water", dimensions=Dim.NONE, internal=set_regions(
            0.0, (Box(min=(0, 0, -1), max=(0.15, 0.3, 1)), 1.0),
        ))
        field("T", bc={"floor": FixedValueBC(value=set_regions(
            300.0, (Box(min=(4.5, -1, 4.5), max=(5.5, 1, 5.5)), 600.0),
        ))})
    """
    return RegionValues(default, regions)


@contextmanager
def _case_mesh(case: CaseDir) -> Iterator[tuple[Optional[pyf.Time], Optional[pyf.fvMesh]]]:
    """The case's ``Time`` and ``fvMesh`` where it has them, with ``FOAM_CASE`` set meanwhile."""
    with _case_environment(case.path):
        if not (case.path / "system" / "controlDict").is_file():
            yield None, None
            return
        # Constructing the Time also sets the write precision from the controlDict.
        run_time = pyf.Time(str(case.path.parent), case.path.name)
        meshed = (case.path / "constant" / "polyMesh").is_dir()
        yield run_time, pyf.fvMesh(run_time) if meshed else None


def _require_mesh(mesh: Optional[pyf.fvMesh], name: str, reason: str) -> pyf.fvMesh:
    """The mesh, or a ValueError saying that *reason* needs it."""
    if mesh is None:
        raise ValueError(f"field({name!r}): {reason} needs the mesh; put it after block_mesh()")
    return mesh


def _time_name(run_time: Optional[pyf.Time], time: float) -> str:
    """The folder OpenFOAM names *time*, under the case's ``timeFormat``/``timePrecision``."""
    if run_time is None:
        # OpenFOAM's defaults: timeFormat general, timePrecision 6.
        return f"{time:.6g}"
    # pybFoam's Time cannot be set to a value, only stepped by deltaT.
    if time != run_time.value():
        run_time.setDeltaT(time - run_time.value(), False)
        run_time.increment()
    return str(run_time.timeName())


def _internal_value(
    internal: Union[UniformValue, CellValues],
    mesh: Optional[pyf.fvMesh],
    name: str,
    kind: FieldKind,
) -> Union[UniformValue, NonUniform]:
    """A uniform value as it is, other values checked against the mesh's cells or faces if any."""
    if isinstance(internal, (int, float, tuple)):
        return internal
    if callable(internal):
        mesh = _require_mesh(mesh, name, "a callable")
        values = np.asarray(internal(mesh), dtype=float)
    else:
        values = np.asarray(internal, dtype=float)
        if mesh is None:
            # A C++ case is meshed only after it is built, so there is nothing to check against.
            return NonUniform(nonuniform=values.tolist())
    count, unit = (
        (mesh.nCells(), "cells") if kind == VOLUME else (mesh.nInternalFaces(), "internal faces")
    )
    if len(values) != count:
        raise ValueError(
            f"field {name!r}: internal has {len(values)} values but the mesh has {count} {unit}"
        )
    return NonUniform(nonuniform=values.tolist())


def _value_literal(value: Union[UniformValue, NonUniform]) -> str:
    """The ``internalField`` literal: ``uniform`` or ``nonuniform List<…>``."""
    if isinstance(value, NonUniform):
        return to_nonuniform_literal(value.nonuniform)
    return str(to_uniform_literal(value))


def _is_vector(value: Union[UniformValue, NonUniform]) -> bool:
    if isinstance(value, NonUniform):
        return bool(value.nonuniform) and isinstance(value.nonuniform[0], list)
    return isinstance(value, tuple)


def _define(
    case: CaseDir,
    path: Path,
    value: Union[UniformValue, NonUniform, None],
    dimensions: Union[Dim, Sequence[int], None],
    kind: FieldKind,
) -> None:
    """Write the header of a new field file, whose class follows *value* and *kind*."""
    if dimensions is None or value is None:
        raise ValueError(
            f"{path}: field() defines this new field, which needs dimensions= (e.g. Dim.NONE) "
            "and internal="
        )
    header = {
        **foam_header(path),
        "class": ("vol" if kind == VOLUME else "surface")
        + ("VectorField" if _is_vector(value) else "ScalarField"),
        "object": path.name,
    }
    write(str(path.relative_to(case.path)), {"FoamFile": header})(case)


def _dimensions_literal(dimensions: Union[Dim, Sequence[int]]) -> str:
    exponents = dimensions.exponents if isinstance(dimensions, Dim) else list(dimensions)
    return "[" + " ".join(str(exponent) for exponent in exponents) + "]"


def _patch_conditions(
    bc: Mapping[Union[str, AllPatches], BaseModel], mesh: Optional[pyf.fvMesh], name: str
) -> dict[str, dict[str, Any]]:
    """Each patch's ``boundaryField`` entry, :data:`ALL_PATCHES` expanded to the mesh's patches."""
    if mesh is not None:
        _require_known_patches(bc, mesh, name)
    conditions: dict[str, dict[str, Any]] = {}
    if ALL_PATCHES in bc:
        patches = _require_mesh(mesh, name, "ALL_PATCHES").boundaryMesh()
        for index in range(len(patches)):
            patch = str(patches[index].name())
            # As OpenFOAM's ".*" key does, an empty patch gets its own empty condition.
            empty = str(patches[index].type()) == "empty"
            conditions[patch] = (
                {"type": "empty"} if empty else _condition(bc[ALL_PATCHES], patch, mesh, name)
            )
    for key, model in bc.items():
        if isinstance(key, str):
            conditions[key] = _condition(model, key, mesh, name)
    return conditions


def _require_known_patches(
    bc: Mapping[Union[str, AllPatches], BaseModel], mesh: pyf.fvMesh, name: str
) -> None:
    """Raise if *bc* names a patch the mesh lacks, which a typo would add to the file."""
    patches = mesh.boundaryMesh()
    known = [str(patches[index].name()) for index in range(len(patches))]
    unknown = [key for key in bc if isinstance(key, str) and key not in known]
    if unknown:
        raise ValueError(
            f"field({name!r}): the mesh has no patch {', '.join(unknown)}; "
            f"its patches are {', '.join(known)}"
        )


def _condition(
    model: BaseModel, patch: str, mesh: Optional[pyf.fvMesh], name: str
) -> dict[str, Any]:
    """A boundary condition's entries, its values as OpenFOAM literals, regions evaluated."""
    regions = {key: value for key, value in model if isinstance(value, RegionValues)}
    if regions:
        centres = _face_centres(_require_mesh(mesh, name, "set_regions"), patch)
        evaluated = {
            key: NonUniform(nonuniform=value.at(centres).tolist()) for key, value in regions.items()
        }
        model = model.model_copy(update=evaluated)
    return model.model_dump(context={"format": "openfoam"}, exclude_none=True)


def _face_centres(mesh: pyf.fvMesh, patch: str) -> np.ndarray[Any, Any]:
    """The centres of the faces of the mesh's patch *patch*, shape ``(n, 3)``."""
    patches = mesh.boundaryMesh()
    for index in range(len(patches)):
        if str(patches[index].name()) == patch:
            return np.asarray(patches[index].faceCentres())
    raise KeyError(f"the mesh has no patch {patch!r}")
