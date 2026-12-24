# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Read the Python boundary conditions of a field file and apply them to the live field."""

import inspect
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Callable, get_args, get_origin

import pybFoam as foam

import neofoam.neofoam_bindings as neofoam_bindings
from neofoam.fields.boundary import BoundaryPatch, MixedBoundaryCondition, Vec3
from neofoam.fields.boundary.condition import Value, return_type
from neofoam.framework.context import Context
from neofoam.framework.initialization import InitStep, model
from neofoam.io.dictfile import DictFile

__all__ = [
    "MixedBoundaryCondition",
    "MixedPatch",
    "active_patches",
    "boundary_steps",
    "load_mixed_patches",
    "needs_reference",
    "prepare_boundaries",
    "steps_without_dependencies",
    "update_boundaries",
]

_VALUE_TYPES: dict[str, Any] = {"volScalarField": float, "volVectorField": Vec3}


@dataclass(frozen=True)
class Dependency:
    """Where one ``evaluate`` parameter is found in the context."""

    kind: str
    name: str
    required: bool

    @property
    def step(self) -> str:
        return f"{self.kind}.{self.name}"


@dataclass(frozen=True)
class MixedPatch:
    """A plugin configured on one patch of a field file."""

    path: Path
    patch: str
    condition: Any
    dependencies: dict[str, Dependency]

    @property
    def field(self) -> str:
        return self.path.name

    def index(self, mesh: Any) -> int:
        """The index of the patch in the mesh."""
        boundary = mesh.boundary()
        return next(i for i in range(boundary.size()) if str(boundary[i].name()) == self.patch)

    def write(self, file: DictFile) -> None:
        """Update the plugin's entries and leave the other patch entries as they are."""
        patch = file.subDict(("boundaryField", self.patch))
        entries = self.condition.model_dump(by_alias=True)
        patch.set("bc_type", entries.pop("model_type"))
        for key, value in entries.items():
            patch.set(key, value)

    def update(self, field: Any, mesh: Any, find: Callable[[Dependency], Any]) -> None:
        """Evaluate the plugin and store its coefficients; ``find`` returns a dependency."""
        patch = BoundaryPatch.find(
            mesh,
            self.patch,
            field,
            self.path.parent,
            lambda name: find(Dependency("models", f"dimensions.{name}", False)),
        )
        arguments = {name: find(dependency) for name, dependency in self.dependencies.items()}
        if "patch" in inspect.signature(self.condition.evaluate).parameters:
            arguments["patch"] = patch
        coefficients = self.condition.evaluate(**arguments).coefficients
        neofoam_bindings.set_patch(field, patch.index, *coefficients)


def _dependencies(condition: Any, entries: dict[str, str]) -> dict[str, Dependency]:
    """The context entries the parameters of ``evaluate`` stand for, renamed by the patch."""
    dependencies = {}
    for name, parameter in inspect.signature(condition.evaluate).parameters.items():
        if name == "patch":
            continue
        annotation = parameter.annotation
        kind = get_args(annotation)[1] if get_origin(annotation) is Annotated else "fields"
        required = parameter.default is inspect.Parameter.empty
        dependencies[name] = Dependency(kind, entries.get(name, name), required)
    return dependencies


def _create_condition(entries: dict[str, str], value_type: Any) -> Any:
    """The plugin named by ``bc_type``, for scalar or vector values if it is generic."""
    config = {**entries, "model_type": entries["bc_type"]}
    condition = MixedBoundaryCondition.create(plugin=config).plugin  # type: ignore[attr-defined]
    if type(condition).__pydantic_generic_metadata__["parameters"]:
        return type(condition)[value_type].model_validate(config)
    return condition


def load_mixed_patches(path: Path) -> list[MixedPatch]:
    """The plugins configured in a field file, none if it is missing; needs no live field."""
    if not path.is_file():
        return []
    root = foam.dictionary.read(str(path))
    header = root.subDict("FoamFile")
    value_type = _VALUE_TYPES.get(header.get[str]("class"))
    patches = root.subDict("boundaryField")
    mixed_patches = []
    for name in map(str, patches.toc()):
        patch = patches.subDict(name)
        if not patch.found("bc_type"):
            continue
        if patch.get[str]("type") != "mixed":
            raise ValueError(f"{path}: patch {name} has a bc_type, which requires type mixed")
        entries = {
            key: patch.get[str](key) for key in map(str, patch.toc()) if not patch.isDict(key)
        }
        condition = _create_condition(entries, value_type)
        mixed_patches.append(MixedPatch(path, name, condition, _dependencies(condition, entries)))
    return mixed_patches


def boundary_steps(path: Path) -> list[InitStep]:
    """One step per plugin patch in a field file, run after the fields the plugin needs.

    It evaluates the plugin once, so the field starts with the right boundary values, and keeps it
    in the context for :func:`update_boundaries`.
    """
    return [
        model(
            f"boundary.{patch.field}.{patch.patch}",
            partial(_initialize, patch),
            depends_on=[
                "mesh",
                f"fields.{patch.field}",
                *(d.step for d in patch.dependencies.values() if d.required),
            ],
            optional=[d.step for d in patch.dependencies.values() if not d.required],
        )
        for patch in load_mixed_patches(path)
    ]


def _initialize(patch: MixedPatch, work: dict[str, Any]) -> MixedPatch:
    """The initializer of a boundary step."""
    field = work[f"fields.{patch.field}"]
    patch.update(field, work["mesh"], lambda dependency: work.get(dependency.step))
    _correct(field, work["mesh"], [patch])
    return patch


def active_patches(context: Context, name: str) -> list[MixedPatch]:
    """The plugin patches of the field ``name``."""
    models = context.models.values()
    return [patch for patch in models if isinstance(patch, MixedPatch) and patch.field == name]


def _correct(field: Any, mesh: Any, patches: list[MixedPatch]) -> None:
    """Compute the face values of the plugin patches from their stored coefficients."""
    if hasattr(field, "correct_boundary_conditions"):
        field.correct_boundary_conditions()
        return
    # A patch with OpenFOAM's condition may not be ready, as fixedFluxPressure before the flux
    for patch in patches:
        neofoam_bindings.correct_patch(field, patch.index(mesh))


def _update(context: Context, name: str, patches: list[MixedPatch]) -> None:
    """Store new coefficients, from the fields and models that are in the context now."""
    for patch in patches:
        patch.update(
            context.fields[name],
            context.mesh,
            lambda source: getattr(context, source.kind).get(source.name),
        )


def update_boundaries(context: Context, name: str) -> None:
    """Evaluate the Python boundary conditions of a field and compute their face values.

    Call it after the field changed; :func:`prepare_boundaries` is for a matrix about to be built.
    The conditions see the fields and models that are in the context now. Works the same for NeoN
    and pybFoam fields. In between, the field's own correction keeps the coefficients. A field
    without Python boundary conditions is left alone.

    Example::

        prepare_boundaries(ctx, "T")
        solve(equation(ctx.fields["T"]))
        update_boundaries(ctx, "T")
    """
    patches = active_patches(context, name)
    if patches:
        _update(context, name, patches)
        _correct(context.fields[name], context.mesh, patches)


def prepare_boundaries(context: Context, name: str) -> None:
    """Evaluate the Python boundary conditions of a field for the matrix built from it next.

    As in OpenFOAM's ``updateCoeffs``, a :class:`Value` takes effect at once. The other
    conditions only change the matrix; their face values follow with :func:`update_boundaries`.

    Example::

        prepare_boundaries(ctx, "T")
        matrix = fvScalarMatrix(fvm.ddt(ctx.fields["T"]))
    """
    patches = active_patches(context, name)
    fixed = [patch for patch in patches if return_type(patch.condition) is Value]
    if fixed:
        _update(context, name, fixed)
        _correct(context.fields[name], context.mesh, fixed)
    _update(context, name, [patch for patch in patches if patch not in fixed])


def needs_reference(mesh: Any, path: Path) -> bool:
    """Whether no patch of a scalar field file fixes the value, so that its level is free.

    That is the case for the pressure of a closed domain. A Python boundary condition answers
    with its return type, a native patch as in OpenFOAM, which reads the file at the current time.
    """
    conditions = {patch.patch: patch.condition for patch in load_mixed_patches(path)}
    # not registered: a pybFoam field of this name may be live
    field: Any = foam.volScalarField.read_field(mesh, path.name, False)
    return not any(
        return_type(conditions[patch.name()]).fixes_value
        if patch.name() in conditions
        else patch.fixesValue()
        for patch in field.boundaryFieldRef()
    )


def steps_without_dependencies(path: Path) -> list[str]:
    """The boundary steps of a field file that need no other field.

    A flux made from the field depends on them, so that it starts from the evaluated values.
    """
    return [
        f"models.boundary.{patch.field}.{patch.patch}"
        for patch in load_mixed_patches(path)
        if not any(dependency.required for dependency in patch.dependencies.values())
    ]
