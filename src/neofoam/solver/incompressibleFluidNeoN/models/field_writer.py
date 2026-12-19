# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

# NB: no ``from __future__ import annotations`` — keeps parity with the framework
# model modules (the dependency_resolver matches ``param.annotation is Context``).

"""NeoN backend wiring for the framework ``fieldWriter`` core Model.

The *model* itself — load ``WriteControlConfig``, build a ``FieldWriter``, and
the per-step ``write_output`` operation — lives in the framework and is
re-exported here so the solver entrypoint and ``create_fields`` keep importing
the same names.

This module adds only what is NeoN-specific (DIP): NeoN fields live in the
NeoN ``Database``, not the OpenFOAM objectRegistry, so the pybFoam registry
write (``Time.write(True)``) cannot see them. :class:`FieldWriteHook` writes
the flagged fields through ``nfb.write_scalar_field`` / ``write_vector_field``
and lets the turbulence model persist its own fields (``nut`` / ``nuTilda``
for SA-DDES), exactly like the legacy port's ``outputTime()`` branch.
"""

from typing import Callable, Literal, Mapping, cast

import pybFoam as pyf

import neofoam.neofoam_bindings as nfb  # NeoFOAM Python bindings
from neofoam.algorithms.field_writer.field_writer import (  # re-exported for the solver
    build,
    fieldWriter,
    write_output,
)
from neofoam.algorithms.field_writer.writer import FieldHook, FieldWriter
from neofoam.framework.initialization import InitStep, model
from neofoam.turbulence.native import NeoNHandle

__all__ = [
    "fieldWriter",
    "build",
    "write_output",
    "FieldWriteHook",
    "writer_backend_steps",
]


@FieldHook.register
class FieldWriteHook(FieldHook):
    """Persist NeoN fields via the NeoN writers (a :class:`FieldHook`).

    Receives only the fields flagged ``write=True`` (``p`` / ``U``, with buoyancy
    ``T`` / ``p_rgh`` / ``alphat``, with VoF ``alpha1`` / ``p_rgh`` / ``phi``), dispatched
    by name to the scalar/vector/flux writer; a turbulence model rides along so
    its own fields land on disk too. The ``RunTimeSync`` backend has already
    synced ``Foam::Time``, so everything lands in the right time directory.
    """

    field_hook_type: Literal["neon"] = "neon"
    # ``object`` rather than the binding types: pydantic would otherwise validate
    # them as arbitrary types and they would break the JSON schema.
    runtime: object = None  # the NeoN RunTime adapter (nfb.RunTime)
    turbulence: object = None  # the turbulence handle (NeoNHandle), if the solver has one
    scalar_names: tuple[str, ...] = ("p", "p_rgh", "alphat", "T", "alpha1")
    vector_names: tuple[str, ...] = ("U",)
    flux_names: tuple[str, ...] = ("phi",)
    # pyf.dimensionSet of a scalar that the case has no start-time file for, by field name.
    dimensions: Mapping[str, object] = {}

    def write_fields(self, fields: Mapping[str, object]) -> None:
        pyf.Info("Writing fields")
        runtime = cast(nfb.RunTime, self.runtime)
        for name, fld in fields.items():
            if name in self.scalar_names:
                nfb.write_scalar_field(fld, runtime, self.dimensions.get(name, pyf.dimless))
            elif name in self.vector_names:
                nfb.write_vector_field(fld, runtime)
            elif name in self.flux_names:
                nfb.write_flux(fld, runtime)
        if self.turbulence is not None:
            cast(NeoNHandle, self.turbulence).write(runtime.mesh)


def writer_backend_steps(
    with_turbulence: bool = True, dimensions: Mapping[str, object] = {}
) -> list[InitStep]:
    """Init steps wiring the NeoN backend into the framework ``fieldWriter``.

    * injects the :class:`FieldWriteHook` into the framework-built
      ``FieldWriter`` (which defaults to a no-op ``NullFieldHook``);
    * registers ``step_reporter`` — the per-step timing report the framework
      ``write_output`` calls (``pybFoam.Time.printExecutionTime``, matching the
      legacy port's per-step print).

    A solver without a ``turbulence`` model passes ``with_turbulence=False``; one that
    computes a scalar the case has no file for passes its ``dimensions``.
    """
    turbulence = ["models.turbulence"] if with_turbulence else []

    def inject_hook(ctx: dict[str, object]) -> FieldHook:
        hook = FieldWriteHook(
            runtime=ctx["_neon_runtime"],
            turbulence=ctx.get("models.turbulence"),
            dimensions=dimensions,
        )
        cast(FieldWriter, ctx["models.writer"]).hook = hook
        return hook

    def make_reporter(ctx: dict[str, object]) -> Callable[[], None]:
        registry = cast(pyf.Time, ctx["_foam_time"])
        return lambda: registry.printExecutionTime()

    return [
        model(
            "writer_hook",
            inject_hook,
            depends_on=["models.writer", "_neon_runtime", *turbulence],
        ),
        model("step_reporter", make_reporter, depends_on=["_foam_time"]),
    ]
