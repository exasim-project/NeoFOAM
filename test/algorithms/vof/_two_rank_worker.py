# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""What the bindings do on this rank's part of a decomposed mesh.

``errors_<rank>.json`` holds what each VoF binding raised, ``velocity_<rank>.npy`` the cell
values of ``update_velocity_buoyant`` and of OpenFOAM's ``U + rAU*reconstruct(phi/rAUf)``.
"""

from __future__ import annotations

import gc
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import neon._neon as nn
import numpy as np
import pybFoam as pyf
from pybFoam import fvc, volScalarField, volVectorField

from neofoam import neofoam_bindings as nfb


def _raised(probe: Callable[[], object]) -> str | None:
    try:
        probe()
    except Exception as exc:  # noqa: BLE001 — the error is the result
        return f"{type(exc).__name__}: {exc}"
    return None


def _buoyant_velocity(rt: Any) -> np.ndarray:
    velocity = nfb.read_vector_volume_field(rt, "URotation")
    rau = nfb.read_scalar_volume_field(rt, "rAU")
    rauf = nfb.create_uniform_surface_field(rt, "rAUf", 2.0)
    result = nfb.read_vector_volume_field(rt, "UTranslation")
    nfb.update_velocity_buoyant(velocity, rau, nfb.create_phi(rt, "URotation"), rauf, result)
    return np.asarray(result.internal_vector().copy_to_host())


def _openfoam_buoyant_velocity(mesh: Any) -> np.ndarray:
    velocity = volVectorField.read_field(mesh, "URotation")
    rau = volScalarField.read_field(mesh, "rAU")
    # a power of two, so multiplying by its inverse is the division of update_velocity_buoyant
    reconstructed = volVectorField(
        pyf.Word("reconstructed"), fvc.reconstruct(fvc.flux(velocity) * 0.5)
    )
    update = np.asarray(rau.internalField())[:, None] * np.asarray(reconstructed.internalField())
    return np.asarray(velocity.internalField()) + update


def _run() -> None:
    """Probe every binding; all NeoN objects die with this frame, before finalize."""
    arg_list = pyf.argList(["neonVofTwoRankWorker", "-parallel"])
    run_time = pyf.Time(arg_list)
    rt = nfb.create_adapter_run_time(run_time, "Serial")
    alpha = nfb.read_scalar_volume_field(rt, "alpha")
    phi = nfb.create_phi(rt, "UTranslation")
    flux = phi * 1.0
    curvature = nfb.create_uniform_volume_field(rt, "K", 0.0)
    controls = nfb.MulesControls(0.02)
    errors = {
        name: _raised(lambda: getattr(nfb, name)(*args))
        for name, args in {
            "interface_nhatf": (alpha,),
            "interface_compression_velocity": (phi, 1.0),
            "add_interface_compression_flux": (alpha, phi, phi, flux),
            "mules_explicit_solve": (alpha, alpha, phi, flux, controls),
            "mules_correct": (alpha, phi, flux, controls),
            "interface_curvature": (phi, curvature),
            "sn_grad_into": (rt, alpha, flux),
        }.items()
    }
    rank = pyf.Pstream.myProcNo()
    Path(f"errors_{rank}.json").write_text(json.dumps(errors, indent=1))
    mesh = pyf.fvMesh(run_time)
    np.save(f"velocity_{rank}.npy", [_buoyant_velocity(rt), _openfoam_buoyant_velocity(mesh)])


if __name__ == "__main__":
    nn.initialize(["neonVofTwoRankWorker"])
    _run()
    gc.collect()
    nn.finalize()
