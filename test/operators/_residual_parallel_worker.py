# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Per-rank residual of the assembled div(phi, T) + laplacian(Gamma, T) system.

Started in the case directory as ``python _residual_parallel_worker.py <executor> [-parallel]``,
under ``mpirun`` for ``-parallel``; every rank writes its cell centres and
``nfb.residual(system, T)`` to ``residual_<rank>.npz``.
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


def _to_numpy(vector: Any) -> np.ndarray:
    return np.asarray(vector.copy_to_host())


def _run(executor: str, parallel: list[str]) -> None:
    """Assemble and evaluate; all NeoN objects die with this frame, before finalize."""
    arg_list = pyf.argList(["residualParallelWorker", *parallel])
    run_time = pyf.Time(arg_list)
    rt = nfb.create_adapter_run_time(run_time, executor)
    temperature = nfb.read_scalar_volume_field(rt, "T")
    temperature.correct_boundary_conditions()
    phi = nfb.create_phi(rt, "U")
    gamma = nfb.create_uniform_surface_field(rt, "Gamma", 1.0)
    expr = (
        nn.ExpressionScalar(rt.executor)
        + nn.imp.div(phi, temperature)
        + nn.imp.laplacian(gamma, temperature)
    )
    eqn = nfb.PDESolverScalar(expr, temperature, rt)
    eqn.assemble()
    residual = _to_numpy(nfb.residual(eqn.linear_system(), temperature))
    centres = np.asarray(rt.mesh.C().internalField())
    np.savez(Path.cwd() / f"residual_{pyf.Pstream.myProcNo()}.npz", C=centres, residual=residual)


def _main() -> None:
    nn.initialize(["residualParallelWorker"])
    _run(sys.argv[1], sys.argv[2:])
    gc.collect()
    nn.finalize()


if __name__ == "__main__":
    _main()
