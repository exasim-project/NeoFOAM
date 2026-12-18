# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Write what each VoF binding raises on this rank's mesh to ``errors_<rank>.json``."""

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
    arg_list = pyf.argList(["neonVofRefusalWorker", "-parallel"])
    run_time = pyf.Time(arg_list)
    rt = nfb.create_adapter_run_time(run_time, "Serial")
    alpha = nfb.read_scalar_volume_field(rt, "alpha")
    phi = nfb.create_phi(rt, "UTranslation")
    flux = phi * 1.0
    controls = nfb.MulesControls(0.02)
    errors = {
        name: _raised(lambda: getattr(nfb, name)(*args))
        for name, args in {
            "upwind_flux": (alpha, phi),
            "vanleer_flux": (alpha, phi),
            "interface_nhatf": (alpha,),
            "interface_compression_velocity": (phi, 1.0),
            "add_interface_compression_flux": (alpha, phi, phi, flux),
            "mules_explicit_solve": (alpha, alpha, phi, flux, controls),
            "mules_correct": (alpha, phi, flux, controls),
            "linear_interpolate": (alpha,),
        }.items()
    }
    Path(f"errors_{pyf.Pstream.myProcNo()}.json").write_text(json.dumps(errors, indent=1))


if __name__ == "__main__":
    nn.initialize(["neonVofRefusalWorker"])
    _run()
    gc.collect()
    nn.finalize()
