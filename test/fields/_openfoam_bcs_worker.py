# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Read the case, correct one field and save its ``xMin`` face values and what the solver sees.

``OpenFOAM`` uses the native patch. ``pybFoam`` and ``NeoN`` go through the solver,
which finds the Python boundary condition from ``bc_type`` in the field file.
"""

import os
import sys
from pathlib import Path
from typing import Any

import neon
import numpy as np
import pybFoam as foam

from neofoam import Solver
from neofoam import neofoam_bindings as bindings
from neofoam.fields.mixed import needs_reference, update_boundaries
from neofoam.framework.context import Context
from neofoam.framework.initialization import lazy
from neofoam.framework.initialization.execution import execute_initialization

FACES = 4  # xMin is the first patch
FOAM_TYPES: dict[str, Any] = {
    "T": foam.volScalarField,
    "p": foam.volScalarField,
    "U": foam.volVectorField,
    "rho": foam.volScalarField,
    "kappa": foam.volScalarField,
    "phi": foam.surfaceScalarField,
    "rhoPhi": foam.surfaceScalarField,
}
NEON_TYPES = {
    foam.volScalarField: neon.ScalarVolumeField,
    foam.volVectorField: neon.VectorVolumeField,
    foam.surfaceScalarField: neon.ScalarSurfaceField,
}


def solve(runtime: Any, backend: str) -> Context:
    """Declare the case fields on a solver and initialize it."""
    solver = Solver("bcComparison")
    for name, foam_type in FOAM_TYPES.items():
        field_type = foam_type if backend == "pybFoam" else NEON_TYPES[foam_type]
        solver.fields.register(name, field_type=field_type, depends_on=["mesh"])

    @solver.initializer
    def initialize() -> Context:
        return execute_initialization(
            [
                lazy("_neon_runtime", lambda _: runtime),
                lazy("mesh", lambda _: runtime.mesh),
                *solver.fields,
            ]
        )

    return solver.instantiate().initialize()


def correct_and_save(backend: str, name: str) -> None:
    args = foam.argList(["bcComparison"])
    time = foam.Time(args)
    runtime = bindings.create_adapter_run_time(time, os.getenv("NEON_TEST_EXECUTOR", "Serial"))

    if backend == "OpenFOAM":
        fields = {key: kind.read_field(runtime.mesh, key) for key, kind in FOAM_TYPES.items()}
        field = fields[name]
        field.correctBoundaryConditions()
    else:
        context = solve(runtime, backend)
        field = context.fields[name]
        update_boundaries(context, name)

    if backend == "NeoN":
        vector = isinstance(field, neon.VectorVolumeField)
        boundary = bindings.vector_boundary_values(field) if vector else field.boundary_data_value()
        result = {"values": np.asarray(boundary.copy_to_host())[:FACES]}
    else:
        result = {"values": np.asarray(field["xMin"])}

    if name != "U":  # only a scalar field can need a reference level
        if backend == "OpenFOAM":
            fixed = any(patch.fixesValue() for patch in field.boundaryFieldRef())
            result["needs_reference"] = np.array(not fixed)
        else:
            result["needs_reference"] = np.array(needs_reference(context.mesh, Path("0") / name))

    np.savez("xMin.npz", **result)


if __name__ == "__main__":
    neon.initialize(["bcComparison"])
    correct_and_save(sys.argv[1], sys.argv[2])
    sys.stdout.flush()
    # The result is on disk. Skip the OpenFOAM and Kokkos teardown order at exit.
    os._exit(0)
