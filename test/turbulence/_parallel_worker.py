# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Owned turbulence fields per rank after one correct step: ``<executor> <backend> [-parallel]``."""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path
from typing import Any

import neon._neon as nn
import numpy as np
import pybFoam as pyf

from neofoam import neofoam_bindings as nfb
from neofoam.turbulence.config import TurbulencePropertiesConfig
from neofoam.turbulence.selection import select_turbulence_model

os.environ.setdefault("FOAM_SIGFPE", "false")

#: The time step (the case's controlDict deltaT).
DELTA_T = 5.0e-5

#: The fields a closure may own, beyond nut.
TRANSPORTED = ("k", "epsilon", "omega")


def _runtime(executor: str, parallel: list[str]) -> tuple[Any, Any, Any]:
    """argList, Time and the NeoN runtime, its fvSchemes and fvSolution mapped."""
    arg_list = pyf.argList(["turbulenceParallelWorker", *parallel])
    run_time = pyf.Time(arg_list)
    rt = nfb.create_adapter_run_time(run_time, executor)
    rt.fv_schemes_dict = nfb.map_fv_schemes(rt.fv_schemes_dict)
    solvers = rt.fv_solution_dict.subDict("solvers")
    for name in TRANSPORTED:
        for solver_name in (name, f"{name}Final"):
            if solvers.contains(solver_name):
                solvers.insert_dict(solver_name, nfb.map_fv_solution(solvers.subDict(solver_name)))
    rt.dt = DELTA_T
    return arg_list, run_time, rt


def _run(executor: str, backend: str, parallel: list[str]) -> None:
    """One correct step; all NeoN objects die with this frame, before finalize."""
    # Time keeps a raw reference to the argList: both stay alive while the runtime is used
    _arg_list, _run_time, rt = _runtime(executor, parallel)
    velocity = nfb.read_vector_volume_field(rt, "U")
    phi = nfb.create_phi(rt, "U")
    nu = nfb.create_uniform_volume_field(rt, "nu", nfb.read_transport_viscosity(rt))
    fields: dict[str, Any] = {}
    if backend == "native":
        model = nfb.create_turbulence_model(rt, nu)
        model.validate(velocity)
        model.correct(velocity, phi, rt)
        fields["nut"] = model.nut()
    else:
        cfg = TurbulencePropertiesConfig.load(case_dir=str(Path.cwd()))
        model = select_turbulence_model(cfg, fallback=False, runtime=rt, nu=nu, case_dir=Path.cwd())
        model.validate(velocity)
        model.correct(velocity, phi, rt)
        for name in ("nut", *TRANSPORTED):
            try:
                fields[name] = model.field(name)
            except KeyError:
                continue
    values = {name: np.asarray(f.internal_vector().copy_to_host()) for name, f in fields.items()}
    centres = np.asarray(rt.mesh.C().internalField())
    np.savez(Path.cwd() / f"fields_{pyf.Pstream.myProcNo()}.npz", C=centres, **values)


def _main() -> None:
    nn.initialize(["turbulenceParallelWorker"])
    _run(sys.argv[1], sys.argv[2], sys.argv[3:])
    gc.collect()
    nn.finalize()


if __name__ == "__main__":
    _main()
