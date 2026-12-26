# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The potential-flow solve of the potentialFoam tool on NeoN, on the case's executor."""

from pathlib import Path
from typing import Any, Optional

import neon._neon as nn  # NeoN Python bindings
import numpy as np
import pybFoam as pyf

from neofoam import neofoam_bindings as nfb
from neofoam.solver.neon_runtime import case_executor, ensure_neon_initialized

# The NeoN condition (type, value key) of each OpenFOAM patch type Phi can have
_CONDITIONS = {
    "fixedValue": ("fixedValue", "fixedValue"),
    "zeroGradient": ("fixedGradient", "fixedGradient"),
    "empty": ("empty", None),
}


def _neon_runtime(time: Any, region: Optional[str]) -> Any:
    """The NeoN runtime of ``region``'s mesh, or of the case's mesh, on the case's executor."""
    ensure_neon_initialized(["potentialFoam"])
    runtime = nfb.create_adapter_run_time(
        time, case_executor(Path("."), region), region=region or "region0"
    )
    runtime.fv_schemes_dict = nfb.map_fv_schemes(runtime.fv_schemes_dict)
    nfb.map_solver_settings(runtime.fv_solution_dict.subDict("solvers"), "Phi")
    return runtime


def _condition(runtime: Any, patch: Any, index: int) -> Any:
    """The NeoN condition of the OpenFOAM patch field ``patch`` of Phi."""
    if patch.type() not in _CONDITIONS:
        raise ValueError(
            f"preprocess.potentialFoam: the NeoN backend has no condition for the "
            f"{patch.type()} patch {patch.name()} of Phi"
        )
    neon_type, value_key = _CONDITIONS[patch.type()]
    condition = nn.Dictionary()
    condition.insert_string("type", neon_type)
    if value_key is not None:
        condition.insert_double(value_key, 0.0)
    return nn.ScalarVolumeBoundary(runtime.nf_mesh, condition, index)


def _neon_potential(runtime: Any, potential: Any) -> Any:
    """The OpenFOAM field ``potential`` on NeoN: its conditions, fixed values and cells."""
    boundary = potential.boundaryFieldRef()
    conditions = [_condition(runtime, boundary[i], i) for i in range(len(boundary))]
    field = nn.ScalarVolumeField(runtime.executor, "Phi", runtime.nf_mesh, conditions)
    for i in range(len(boundary)):
        if boundary[i].fixesValue():
            values = potential[boundary[i].name()]
            field.set_patch_fixed_values(i, np.ascontiguousarray(values, dtype=float))
    # sets the boundary values too, which a new field holds none of
    nfb.copy_from_host(field, np.ascontiguousarray(potential.internalField(), dtype=float))
    return field


def _copy(flux: Any) -> Any:
    """A copy of the NeoN surface field ``flux``."""
    copy = type(flux)(flux.exec(), flux.name, flux.mesh())
    copy.assign(flux)
    return copy


def _correct_flux(runtime: Any, flux: Any, potential: Any) -> None:
    """Solve for ``potential`` and take its flux off ``flux``, in the non-orthogonal loop."""
    control = pyf.pisoControl(runtime.mesh, pyf.Word("potentialFlow"))
    unity = nfb.create_uniform_surface_field(runtime, "1", 1.0)
    while control.correctNonOrthogonal():
        potential_eqn = nfb.PDESolverScalar(
            nn.imp.laplacian(unity, potential) - nn.exp.div(flux), potential, runtime
        )
        # what update_face_velocity adds back on a non-orthogonal mesh
        potential_eqn.keep_face_flux_correction(True)
        potential_eqn.solve()
        # NeoN's solve, unlike OpenFOAM's, leaves a zeroGradient patch at its old values
        potential.correct_boundary_conditions()
        if control.finalNonOrthogonalIter():
            nfb.update_face_velocity(_copy(flux), potential_eqn, flux)


def _patch_faces(runtime: Any, patch: str) -> slice:
    """The slice of NeoN's boundary faces that are ``patch``'s."""
    index = int(runtime.mesh.boundary().findPatchID(patch))
    offset = runtime.nf_mesh.boundary_mesh().offset()
    return slice(offset[index], offset[index + 1])


def _write(neon_field: Any, foam_field: Any, runtime: Any) -> None:
    """Write ``foam_field`` with the cell and patch values of ``neon_field``."""
    cells = np.ascontiguousarray(np.asarray(neon_field.internal_vector().copy_to_host()))
    foam_field["internalField"] = type(foam_field["internalField"])(cells)
    faces = np.asarray(neon_field.boundary_data_value().copy_to_host())
    boundary = foam_field.boundaryFieldRef()
    for i in range(len(boundary)):
        if len(boundary[i]):  # an empty patch holds no values in OpenFOAM
            # OpenFOAM's forced assignment, which sets fixed-value patches too
            boundary[i] == faces[_patch_faces(runtime, boundary[i].name())]
    pyf.write(foam_field)


def _solve_potential_flow(
    runtime: Any, velocity: Any, potential: Any, flux: Any, writephi: bool
) -> None:
    """Solve the potential flow on NeoN and write it to the OpenFOAM fields on its mesh."""
    neon_velocity = nfb.read_vector_volume_field(runtime, "U")
    nn.fill(neon_velocity.internal_vector(), nn.Vec3(0.0, 0.0, 0.0))
    neon_velocity.correct_boundary_conditions()
    neon_flux = nfb.flux(neon_velocity)
    _correct_flux(runtime, neon_flux, _neon_potential(runtime, potential))
    neon_velocity.assign(nn.reconstruct(neon_flux))
    neon_velocity.correct_boundary_conditions()
    _write(neon_velocity, velocity, runtime)
    if writephi:
        _write(neon_flux, flux, runtime)
