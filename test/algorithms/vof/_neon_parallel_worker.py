# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Per-rank probe of the VoF bindings on a decomposed case, one ``mpirun`` rank each.

Started as ``mpirun -np 2 python _neon_parallel_worker.py <case_dir>``; every rank
reads ``alpha`` and builds ``phi`` on its subdomain, whose mesh has a processor
patch, calls each VoF face operator and MULES binding, and writes what each one
raised (``"<type>: <message>"``, or None) to ``parallel_errors_<rank>.json``.
"""

from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

import neon._neon as nn
import pybFoam as pyf

from neofoam import neofoam_bindings as nfb


def _probes(rt: Any, alpha: Any, phi: Any, u: Any) -> dict[str, Callable[[], object]]:
    """Every binding whose boundary loop would treat a processor face as a patch face."""
    return {
        "upwind_flux": lambda: nfb.upwind_flux(alpha, phi),
        "vanleer_flux": lambda: nfb.vanleer_flux(rt, alpha, phi),
        "interface_nhatf": lambda: nfb.interface_nhatf(rt, alpha),
        "interface_compression_velocity": lambda: nfb.interface_compression_velocity(phi, 1.0),
        "add_interface_compression_flux": lambda: nfb.add_interface_compression_flux(
            rt, alpha, phi, phi, phi * 1.0
        ),
        "mules_explicit_solve": lambda: nfb.mules_explicit_solve(
            alpha, alpha, phi, phi * 1.0, nfb.MulesControls(0.02)
        ),
        "mules_correct": lambda: nfb.mules_correct(alpha, phi, phi * 1.0, nfb.MulesControls(0.02)),
        "linear_interpolate": lambda: nfb.linear_interpolate(rt, alpha),
        "interface_curvature": lambda: nfb.interface_curvature(
            phi, nfb.create_uniform_volume_field(rt, "K", 0.0)
        ),
        "gravity_face_force": lambda: nfb.gravity_face_force(rt, phi, alpha),
        "surface_tension_face_force": lambda: nfb.surface_tension_face_force(rt, alpha, alpha),
        "buoyant_momentum_flux": lambda: nfb.buoyant_momentum_flux(rt, phi, alpha),
        "reconstruct": lambda: nfb.reconstruct(phi, u),
        "update_velocity_buoyant_split": lambda: nfb.update_velocity_buoyant_split(
            u, alpha, phi, phi, u
        ),
    }


def _raised(probe: Callable[[], object]) -> str | None:
    try:
        probe()
    except Exception as exc:  # noqa: BLE001 — the error is the result
        return f"{type(exc).__name__}: {exc}"
    return None


def _run(case_dir: Path) -> None:
    """Probe every binding; all NeoN objects die with this frame, before finalize."""
    os.chdir(case_dir)
    arg_list = pyf.argList(["neonVofParallelWorker", "-parallel"])
    run_time = pyf.Time(arg_list)
    rt = nfb.create_adapter_run_time(run_time, "Serial")
    alpha = nfb.read_scalar_volume_field(rt, "alpha")
    phi = nfb.create_phi(rt, "U")
    u = nfb.read_vector_volume_field(rt, "U")
    errors = {name: _raised(probe) for name, probe in _probes(rt, alpha, phi, u).items()}
    rank = pyf.Pstream.myProcNo()
    (case_dir / f"parallel_errors_{rank}.json").write_text(json.dumps(errors, indent=1))


def _main() -> None:
    nn.initialize(["neonVofParallelWorker"])
    _run(Path(sys.argv[1]).resolve())
    gc.collect()
    nn.finalize()


if __name__ == "__main__":
    _main()
