# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Write what the bindings return and raise on this rank to ``rank_<n>.json``."""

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
    """rAUf varies: phi alone is equal on opposite faces of a cell, which hides a dropped one."""
    velocity = nfb.read_vector_volume_field(rt, "URotation")
    rau = nfb.read_scalar_volume_field(rt, "rAU")
    rauf = nn.exp.interpolate(rau, nn.TokenList(["linear"]))
    result = nfb.read_vector_volume_field(rt, "UTranslation")
    nfb.update_velocity_buoyant(velocity, rau, nfb.create_phi(rt, "URotation"), rauf, result)
    return np.asarray(result.internal_vector().copy_to_host())


def _openfoam_buoyant_velocity(mesh: Any) -> np.ndarray:
    velocity = volVectorField.read_field(mesh, "URotation")
    rau = volScalarField.read_field(mesh, "rAU")
    update = rau * fvc.reconstruct(fvc.flux(velocity) / fvc.interpolate(rau))
    result = volVectorField(pyf.Word("result"), velocity + update)
    return np.array(result.internalField())


def _sn_grad(rt: Any) -> np.ndarray:
    """Of ``alpha.water``, whose correction needs the gradient of the other rank's cells."""
    result = nfb.sn_grad(rt, nfb.read_scalar_volume_field(rt, "alpha.water"))
    parts = (result.internal_vector(), result.boundary_data_value())
    return np.concatenate([np.asarray(part.copy_to_host()) for part in parts])


def _openfoam_sn_grad(mesh: Any) -> np.ndarray:
    result = fvc.snGrad(volScalarField.read_field(mesh, "alpha.water")).ref()
    rank = pyf.Pstream.myProcNo()
    patches = ("walls", f"procBoundary{rank}to{1 - rank}")
    return np.concatenate(
        [np.array(result.internalField()), *(np.array(result[p]) for p in patches)]
    )


def _run() -> None:
    """Probe every binding; all NeoN objects die with this frame, before finalize."""
    arg_list = pyf.argList(["neonVofParallelWorker", "-parallel"])
    run_time = pyf.Time(arg_list)
    rt = nfb.create_adapter_run_time(run_time, "Serial")
    alpha = nfb.read_scalar_volume_field(rt, "alpha")
    phi = nfb.create_phi(rt, "UTranslation")
    flux = phi * 1.0
    controls = nfb.MulesControls(0.02)
    errors = {
        name: _raised(lambda: getattr(nfb, name)(*args))
        for name, args in {
            "interface_nhatf": (alpha,),
            "interface_compression_velocity": (phi, 1.0),
            "add_interface_compression_flux": (alpha, phi, phi, flux),
            "mules_explicit_solve": (alpha, alpha, phi, flux, controls),
            "mules_correct": (alpha, phi, flux, controls),
            "interface_curvature": (phi,),
        }.items()
    }
    rotation = nfb.create_phi(rt, "URotation")
    alpha_smooth = nfb.read_scalar_volume_field(rt, "alphaSmooth")
    alpha_smooth.correct_boundary_conditions(rotation)
    courant = nfb.courant_numbers(alpha_smooth, rotation, 0.02)
    mesh = pyf.fvMesh(run_time)
    result = {
        "errors": errors,
        "courant": list(courant),
        "velocity": _buoyant_velocity(rt).tolist(),
        "openfoam_velocity": _openfoam_buoyant_velocity(mesh).tolist(),
        "sn_grad": _sn_grad(rt).tolist(),
        "openfoam_sn_grad": _openfoam_sn_grad(mesh).tolist(),
    }
    Path(f"rank_{pyf.Pstream.myProcNo()}.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    nn.initialize(["neonVofParallelWorker"])
    _run()
    gc.collect()
    nn.finalize()
