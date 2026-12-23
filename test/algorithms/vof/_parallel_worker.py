# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Write this rank's Courant numbers and what each VoF binding raises to ``rank_<n>.json``."""

from __future__ import annotations

import gc
import json
from collections.abc import Callable
from pathlib import Path

import neon._neon as nn
import pybFoam as pyf

from neofoam import neofoam_bindings as nfb


def _raised(probe: Callable[[], object]) -> str | None:
    try:
        probe()
    except Exception as exc:  # noqa: BLE001 — the error is the result
        return f"{type(exc).__name__}: {exc}"
    return None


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
        }.items()
    }
    rotation = nfb.create_phi(rt, "URotation")
    alpha_smooth = nfb.read_scalar_volume_field(rt, "alphaSmooth")
    alpha_smooth.correct_boundary_conditions(rotation)
    courant = nfb.courant_numbers(alpha_smooth, rotation, 0.02)
    result = {"errors": errors, "courant": list(courant)}
    Path(f"rank_{pyf.Pstream.myProcNo()}.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    nn.initialize(["neonVofParallelWorker"])
    _run()
    gc.collect()
    nn.finalize()
