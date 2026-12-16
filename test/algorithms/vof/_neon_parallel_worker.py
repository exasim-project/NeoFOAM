# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Per-rank VoF bindings and their OpenFOAM values on a decomposed case, one ``mpirun`` rank each.

Started in the case directory as ``mpirun -np 2 python _neon_parallel_worker.py <executor>``;
every rank reads ``alpha`` and ``U`` on its subdomain, whose mesh has a processor patch,
evaluates each VoF binding and the OpenFOAM expression it stands for, and saves both in
NeoN's order to ``parallel_<rank>.npz``: a surface field's internal faces, its processor
faces and then its physical patches in patch order; a volume field's owned cells and its
physical patches (the processor values are the neighbour rank's ghost cells)
(``<binding>`` and ``<binding>_ref``). The MULES bindings run last,
one explicit solve and one correction from the case's alpha, each saving the new alpha and
the limited flux.
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path
from typing import Any

import neon._neon as nn
import numpy as np
import pybFoam as pyf
from pybFoam import fvc, surfaceScalarField, surfaceVectorField, volScalarField, volVectorField

from neofoam import neofoam_bindings as nfb

_C_ALPHA = 1.0
_RAUF = 2.0  # rAUf of the velocity correction; a power of two divides exactly on both sides
_DELTA_T = 0.05  # a Courant number of about 0.3, so the limiter acts at the interface


def _neon(field: Any) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(field.internal_vector().copy_to_host()).reshape(-1),
            np.asarray(field.boundary_data_value().copy_to_host()).reshape(-1),
        ]
    )


def _patches(mesh: Any) -> list[Any]:
    """The mesh's patches; by index, as iterating fvBoundaryMesh aborts in nanobind."""
    boundary = mesh.boundary()
    return [boundary[i] for i in range(len(boundary))]


def _foam(mesh: Any, field: Any) -> np.ndarray:
    """Internal then patch values of every non-empty patch, in patch order."""
    patches = [str(patch.name()) for patch in _patches(mesh) if patch.size() > 0]
    return np.concatenate(
        [np.asarray(field.internalField()).reshape(-1)]
        + [np.asarray(field[name]).reshape(-1) for name in patches]
    )


def _neon_order(mesh: Any, values: np.ndarray, *, surface: bool) -> np.ndarray:
    """``_foam``'s values in NeoN's order: the processor patches after the internal faces of a
    surface field, and dropped from a volume field, whose ghost cells Python does not see."""
    patches = [patch for patch in _patches(mesh) if patch.size() > 0]
    n_internal = mesh.nInternalFaces() if surface else mesh.nCells()
    width = values.size // (n_internal + sum(patch.size() for patch in patches))
    rows = values.reshape(-1, width)
    blocks: dict[bool, list[np.ndarray]] = {True: [], False: []}
    start = n_internal
    for patch in patches:
        blocks[bool(patch.coupled())].append(rows[start : start + patch.size()])
        start += patch.size()
    processor = blocks[True] if surface else []
    return np.concatenate([rows[:n_internal], *processor, *blocks[False]]).reshape(-1)


def _foam_nhatf(mesh: Any, alpha: Any) -> np.ndarray:
    """interfaceProperties' nHatf = gradAlphaf/(|gradAlphaf| + deltaN) & Sf, every face."""
    grad_alpha_f = surfaceVectorField(
        pyf.Word("gradAlphaf"),
        fvc.interpolate(fvc.grad(alpha, scheme="Gauss linear"), scheme="linear"),
    )
    g = _foam(mesh, grad_alpha_f).reshape(-1, 3)
    sf = _foam(mesh, mesh.Sf()).reshape(-1, 3)
    # the cells all have one volume, so the local average is the global one
    delta_n = 1e-8 / np.cbrt(np.asarray(mesh.V()).mean())
    mag = np.sqrt(np.sum(g * g, axis=1))
    return np.sum(g / (mag + delta_n)[:, None] * sf, axis=1)


def _foam_phic(mesh: Any, phi: Any) -> np.ndarray:
    """alphaEqn.H's phic = cAlpha*|phi/magSf|, zeroed on the walls, kept on processor faces."""
    phic: np.ndarray = np.abs(_foam(mesh, phi) / _foam(mesh, mesh.magSf())) * _C_ALPHA
    walls = mesh.boundary()[mesh.boundary().findPatchID(pyf.Word("walls"))]
    phic[walls.start() : walls.start() + walls.size()] = 0.0
    return phic


def _foam_values(mesh: Any, alpha: Any, u: Any, phi: Any) -> dict[str, np.ndarray]:
    """The OpenFOAM expressions the bindings stand for, composed face by face in numpy."""

    def surface(expr: Any) -> np.ndarray:
        return _foam(mesh, surfaceScalarField(pyf.Word("tmp"), expr))

    sn_grad_alpha = surface(fvc.snGrad(alpha))
    alpha_f = surface(fvc.interpolate(alpha, scheme="linear"))
    alpha2_f = surface(
        fvc.interpolate(volScalarField(pyf.Word("alpha2"), -alpha + 1.0), scheme="linear")
    )
    vanleer = surface(fvc.flux(phi, alpha, key="div(phi,alpha)"))
    nhatf = _foam_nhatf(mesh, alpha)
    phir = _foam_phic(mesh, phi) * nhatf
    nhatf_field = surfaceScalarField(
        pyf.Word("nHatf"), phi / pyf.dimensionedScalar("unitVelocity", pyf.dimVelocity, 1.0)
    )
    _assign(mesh, nhatf_field, nhatf)
    reconstructed = _foam(mesh, volVectorField(pyf.Word("rec"), fvc.reconstruct(phi)))
    reconstructed_split = np.asarray(
        volVectorField(pyf.Word("recSplit"), fvc.reconstruct(phi * (1.0 / _RAUF))).internalField()
    )
    alpha_cells = np.asarray(alpha.internalField())
    phi_faces = _foam(mesh, phi)
    return {
        "upwind_flux": surface(fvc.flux(phi, alpha, key="divT_upwind")),
        "vanleer_flux": vanleer,
        "interface_nhatf": nhatf,
        "interface_compression_velocity": _foam_phic(mesh, phi),
        "alpha_phase_flux": vanleer + (phir * alpha2_f) * alpha_f,
        "linear_interpolate": alpha_f,
        "interface_curvature": _foam(mesh, volScalarField(pyf.Word("K"), -fvc.div(nhatf_field))),
        "gravity_face_force": -(phi_faces * sn_grad_alpha),
        "surface_tension_face_force": alpha_f * sn_grad_alpha,
        "buoyant_momentum_flux": (phi_faces - sn_grad_alpha) * _foam(mesh, mesh.magSf()),
        "reconstruct": reconstructed,
        "update_velocity_buoyant_split": (
            np.asarray(u.internalField()) + alpha_cells[:, None] * reconstructed_split
        ).reshape(-1),
    }


def _assign(mesh: Any, field: Any, values: np.ndarray) -> None:
    """Copy internal then patch values (in _foam's order) into an OpenFOAM surface field."""
    n_internal = mesh.nInternalFaces()
    np.asarray(field.internalField())[:] = values[:n_internal]
    for patch in _patches(mesh):
        if patch.size() > 0:
            start = patch.start()
            field[str(patch.name())] = pyf.scalarField(
                values[start : start + patch.size()].tolist()
            )


def _foam_mules(run_time: Any, alpha: Any, phi: Any, phase_flux: np.ndarray) -> dict[str, Any]:
    """MULES::explicitSolve and MULES::correct from alpha, which keeps its values."""
    mesh = alpha.mesh()
    run_time.setDeltaT(_DELTA_T, False)
    values = np.asarray(alpha.internalField())
    initial = values.copy()
    alpha.oldTime().assign(alpha)
    alpha_phi = surfaceScalarField(pyf.Word("alphaPhi"), phi * 1.0)
    _assign(mesh, alpha_phi, phase_flux)
    pyf.mules.explicit_solve(alpha, phi, alpha_phi)
    result = {"mules_explicit_solve": values.copy(), "mules_explicit_flux": _foam(mesh, alpha_phi)}
    values[:] = initial
    alpha.correctBoundaryConditions()

    _assign(mesh, alpha_phi, phase_flux)
    upwind = fvc.flux(phi, alpha, key="divT_upwind")
    correction = surfaceScalarField(pyf.Word("alphaPhiCorr"), alpha_phi - upwind)
    pyf.mules.correct(alpha, alpha_phi, correction)
    result |= {"mules_correct": values.copy(), "mules_correct_flux": _foam(mesh, correction)}
    values[:] = initial
    alpha.correctBoundaryConditions()
    return result


def _neon_phase_flux(rt: Any, alpha: Any, phi: Any) -> Any:
    """alphaPhiUn: the vanLeer flux plus the interface compression flux."""
    phase_flux = nfb.vanleer_flux(rt, alpha, phi)
    phic = nfb.interface_compression_velocity(phi, _C_ALPHA)
    nfb.add_interface_compression_flux(rt, alpha, phic, nfb.interface_nhatf(rt, alpha), phase_flux)
    return phase_flux


def _neon_mules(rt: Any, phi: Any) -> dict[str, np.ndarray]:
    """The MULES bindings, each on a fresh read of alpha."""
    controls = nfb.MulesControls(_DELTA_T)
    alpha = nfb.read_scalar_volume_field(rt, "alpha")
    alpha_old = nfb.read_scalar_volume_field(rt, "alpha")
    alpha_phi = _neon_phase_flux(rt, alpha, phi)
    nfb.mules_explicit_solve(alpha, alpha_old, phi, alpha_phi, controls)
    result = {
        "mules_explicit_solve": np.asarray(alpha.internal_vector().copy_to_host()),
        "mules_explicit_flux": _neon(alpha_phi),
    }
    alpha = nfb.read_scalar_volume_field(rt, "alpha")
    alpha_phi = _neon_phase_flux(rt, alpha, phi)
    correction = alpha_phi - nfb.upwind_flux(alpha, phi)
    nfb.mules_correct(alpha, alpha_phi, correction, controls)
    return result | {
        "mules_correct": np.asarray(alpha.internal_vector().copy_to_host()),
        "mules_correct_flux": _neon(correction),
    }


def _neon_values(rt: Any, alpha: Any, phi: Any, out: Any) -> dict[str, np.ndarray]:
    """The bindings; ``out`` is a scratch vector field the cell-vector results go to."""
    hbya = nfb.read_vector_volume_field(rt, "U")
    phic = nfb.interface_compression_velocity(phi, _C_ALPHA)
    nhatf = nfb.interface_nhatf(rt, alpha)
    phase_flux = _neon_phase_flux(rt, alpha, phi)
    curvature = nfb.create_uniform_volume_field(rt, "K", 0.0)
    nfb.interface_curvature(nhatf, curvature)
    values = {
        "upwind_flux": _neon(nfb.upwind_flux(alpha, phi)),
        "vanleer_flux": _neon(nfb.vanleer_flux(rt, alpha, phi)),
        "interface_nhatf": _neon(nhatf),
        "interface_compression_velocity": _neon(phic),
        "alpha_phase_flux": _neon(phase_flux),
        "linear_interpolate": _neon(nfb.linear_interpolate(rt, alpha)),
        "interface_curvature": _neon(curvature),
        "gravity_face_force": _neon(nfb.gravity_face_force(rt, phi, alpha)),
        "surface_tension_face_force": _neon(nfb.surface_tension_face_force(rt, alpha, alpha)),
        "buoyant_momentum_flux": _neon(nfb.buoyant_momentum_flux(rt, phi, alpha)),
    }
    nfb.reconstruct(phi, out)
    values["reconstruct"] = _neon(out)
    rauf = nfb.create_uniform_surface_field(rt, "rAUf", _RAUF)
    nfb.update_velocity_buoyant_split(hbya, alpha, phi, rauf, out)
    values["update_velocity_buoyant_split"] = np.asarray(
        out.internal_vector().copy_to_host()
    ).reshape(-1)
    return values


def _run(executor: str) -> None:
    """Evaluate both sides; all NeoN objects die with this frame, before finalize."""
    arg_list = pyf.argList(["neonVofParallelWorker", "-parallel"])
    run_time = pyf.Time(arg_list)
    rt = nfb.create_adapter_run_time(run_time, executor)
    mesh = rt.mesh
    alpha_foam = volScalarField.read_field(mesh, "alpha")
    u_foam = volVectorField.read_field(mesh, "U")
    phi_foam = surfaceScalarField(pyf.Word("phi"), fvc.flux(u_foam))
    expected = _foam_values(mesh, alpha_foam, u_foam, phi_foam)
    expected |= _foam_mules(run_time, alpha_foam, phi_foam, expected["alpha_phase_flux"])

    alpha = nfb.read_scalar_volume_field(rt, "alpha")
    phi = nfb.create_phi(rt, "U")
    out = nfb.read_vector_volume_field(rt, "UScratch")
    actual = _neon_values(rt, alpha, phi, out) | _neon_mules(rt, phi)
    volumes = {"interface_curvature", "reconstruct"}
    cells = {"update_velocity_buoyant_split", "mules_explicit_solve", "mules_correct"}
    expected = {
        name: value if name in cells else _neon_order(mesh, value, surface=name not in volumes)
        for name, value in expected.items()
    }
    rank = pyf.Pstream.myProcNo()
    arrays: dict[str, Any] = actual | {f"{name}_ref": value for name, value in expected.items()}
    np.savez(Path.cwd() / f"parallel_{rank}.npz", **arrays)


def _main() -> None:
    nn.initialize(["neonVofParallelWorker"])
    _run(sys.argv[1])
    gc.collect()
    nn.finalize()


if __name__ == "__main__":
    _main()
