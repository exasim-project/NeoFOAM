# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The fields a solver or model registers, as initialization steps."""

from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence

import neon

import neofoam.neofoam_bindings as neofoam_bindings
from neofoam.fields.mixed import boundary_steps
from neofoam.framework.initialization import InitStep, field

_NEON_READERS = {
    neon.ScalarVolumeField: "read_scalar_volume_field",
    neon.VectorVolumeField: "read_vector_volume_field",
    neon.ScalarSurfaceField: "read_scalar_surface_field",
}


class FieldRegistry:
    """The ``fields`` of a solver or model; iterate it for the initialization steps.

    :meth:`register` stores a declaration, so every iteration gives fresh steps and every context
    its own fields. A field whose file ``0/<name>`` in the current case configures Python boundary
    conditions also contributes the steps that apply them. The files are read on iteration.

    Example::

        solver.fields.register("T", field_type=neon.ScalarVolumeField, depends_on=["mesh"])
        execute_initialization([*mesh_steps, *solver.fields, *transport.fields])
    """

    def __init__(self) -> None:
        self._steps: dict[str, InitStep] = {}

    def register(
        self,
        name: str,
        create: Optional[Callable[[dict[str, Any]], Any]] = None,
        *,
        field_type: Optional[type] = None,
        depends_on: Sequence[str] = (),
        write: bool = False,
    ) -> None:
        """Add a field, made by ``create`` or read from the case as ``field_type``.

        A NeoN ``field_type`` needs the step ``_neon_runtime``, a pybFoam one the step ``mesh``.

        Example::

            model.fields.register("phi", create_flux, depends_on=["fields.U"], write=True)
        """
        if name in self._steps:
            raise ValueError(f"field '{name}' is already registered")
        needs: list[str] = []
        if field_type is not None:
            create, needs = _case_reader(name, field_type)
        if create is None:
            raise ValueError(f"field '{name}' needs a create function or a field_type")
        self._steps[name] = field(name, create, [*depends_on, *needs], write)

    def __iter__(self) -> Iterator[InitStep]:
        for name, step in self._steps.items():
            yield replace(step)
            yield from boundary_steps(Path("0") / name)


def _case_reader(name: str, field_type: Any) -> tuple[Callable[[dict[str, Any]], Any], list[str]]:
    """The function that reads a field from the case, and the step it needs."""
    if field_type in _NEON_READERS:
        read = getattr(neofoam_bindings, _NEON_READERS[field_type])
        return lambda work: read(work["_neon_runtime"], name), ["_neon_runtime"]
    return lambda work: field_type.read_field(work["mesh"], name), ["mesh"]
