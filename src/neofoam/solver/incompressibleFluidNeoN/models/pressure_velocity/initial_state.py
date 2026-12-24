# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The start flux and the pressure reference that PIMPLE and SIMPLE share."""

from pathlib import Path
from typing import cast

import neon._neon as nn  # NeoN Python bindings
import pybFoam as pyf

import neofoam.neofoam_bindings as nfb  # NeoFOAM Python bindings
from neofoam.algorithms import PressureReference
from neofoam.algorithms.pressure_reference import PressureReferenceConfig
from neofoam.fields.boundary.patch import VOLUME_FLUX
from neofoam.fields.mixed import (
    load_mixed_patches,
    needs_reference,
    steps_without_dependencies,
)
from neofoam.framework.initialization import InitStep, field, model

__all__ = ["flux_steps", "read_pressure_reference"]


def _create_phi(context: dict[str, object]) -> nn.ScalarSurfaceField:
    """``phi`` from its file, else the flux of ``U``."""
    runtime = cast(nfb.RunTime, context["_neon_runtime"])
    phi = nfb.create_phi(runtime, "U")
    # create_phi reads phi, or U from its file, which has no evaluated Python conditions
    restarted = (Path(str(runtime.mesh.time().timeName())) / "phi").is_file()
    if steps_without_dependencies(Path("0/U")) and not restarted:
        phi[:] = nfb.exp.flux(cast(nn.VectorVolumeField, context["fields.U"]))
    return cast(nn.ScalarSurfaceField, phi)


def flux_steps() -> list[InitStep]:
    """The steps that create ``phi`` after the boundary conditions of ``U`` it depends on.

    Example::

        return [*pimple.fields, *flux_steps()]
    """
    return [
        # NeoN fields have no dimensions; a boundary condition asks for those of the flux
        model("dimensions.phi", lambda _: VOLUME_FLUX),
        field(
            "phi",
            _create_phi,
            depends_on=[
                "_neon_runtime",
                "fields.U",
                "models.dimensions.phi",
                *steps_without_dependencies(Path("0/U")),
            ],
        ),
    ]


def read_pressure_reference(
    runtime: nfb.RunTime, algorithm: str, solved_field: str = "p"
) -> PressureReference:
    """The reference cell and value of ``p`` from the ``algorithm`` block of fvSolution.

    ``solved_field`` is ``p_rgh`` for a Boussinesq case, which keeps the ``pRefCell`` and
    ``pRefValue`` entries of ``p``.

    Example::

        reference = read_pressure_reference(runtime, "SIMPLE")
    """
    path = Path("0") / solved_field
    if not load_mixed_patches(path):
        solved = {} if solved_field == "p" else {"solved_field_name": solved_field}
        cell, value, needs_ref = nfb.set_ref_cell(runtime, "p", algorithm, **solved)
        return PressureReference(cell=cell, value=value, needs_ref=needs_ref)
    # set_ref_cell would ask the C++ patches, which fix the value
    p = pyf.volScalarField.read_field(runtime.mesh, "p", False)
    needs_ref = needs_reference(runtime.mesh, path)
    entries = PressureReferenceConfig.load(subdict=(algorithm,)).as_foam_dict()
    if needs_ref:
        cell, value = pyf.setRefCell(p, entries, True)
    else:
        cell, value = -1, 0.0
    return PressureReference(cell=cell, value=value, needs_ref=needs_ref)
