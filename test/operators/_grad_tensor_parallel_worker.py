# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Per-rank viscous stress of U with grad(U) from one gradient binding.

Started in the case directory as
``python _grad_tensor_parallel_worker.py <executor> <binding> [-parallel]``, under ``mpirun``
for ``-parallel``; every rank writes its cell centres and the residual of the explicit
div(nu*dev2(T(grad(U)))) to ``stress_<rank>.npz``.
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path
from typing import Any

import neon._neon as nn
import numpy as np
import pybFoam as pyf

from neofoam import neofoam_bindings as nfb


def _gradient(rt: Any, binding: str) -> Any:
    """The gradient operator *binding* names."""
    if binding == "GaussGreenGrad":
        return nfb.GaussGreenGrad(rt)
    return nfb.GradScheme(rt, "U")


def _run(executor: str, binding: str, parallel: list[str]) -> None:
    """Assemble and evaluate; all NeoN objects die with this frame, before finalize."""
    arg_list = pyf.argList(["gradTensorParallelWorker", *parallel])
    run_time = pyf.Time(arg_list)
    rt = nfb.create_adapter_run_time(run_time, executor)
    velocity = nfb.read_vector_volume_field(rt, "U")
    velocity.correct_boundary_conditions()
    nu = nfb.create_uniform_volume_field(rt, "nu", 1.0)
    nut = nfb.create_uniform_volume_field(rt, "nut", 0.0)
    grad_u = _gradient(rt, binding).grad_tensor(velocity)
    expr = nn.ExpressionVector(rt.executor) + nfb.viscous_stress(nu, nut, grad_u)
    eqn = nfb.PDESolverVec3(expr, velocity, rt)
    eqn.assemble()
    stress = np.asarray(nfb.residual(eqn.linear_system(), velocity).copy_to_host())
    centres = np.asarray(rt.mesh.C().internalField())
    np.savez(Path.cwd() / f"stress_{pyf.Pstream.myProcNo()}.npz", C=centres, stress=stress)


def _main() -> None:
    nn.initialize(["gradTensorParallelWorker"])
    _run(sys.argv[1], sys.argv[2], sys.argv[3:])
    gc.collect()
    nn.finalize()


if __name__ == "__main__":
    _main()
