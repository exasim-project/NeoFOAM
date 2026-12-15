# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Rank 1 raises while rank 0 waits for it in a collective; run in a decomposed case.

``python _failing_rank_worker.py <executor>``, once per rank under ``mpirun -np 2``.
Both ranks first read ``p`` onto a NeoN runtime of *executor*, so the abort also has to
end a process that holds NeoN fields on that executor.
"""

from __future__ import annotations

import sys

import numpy as np
import pybFoam as pyf

from neofoam import neofoam_bindings as nfb
from neofoam.foam.parallel import abort_parallel_run_on_uncaught_error
from neofoam.solver.neon_runtime import ensure_neon_initialized


def main() -> None:
    abort_parallel_run_on_uncaught_error()
    ensure_neon_initialized(["failingRank"])
    # Kept bound: Time and the NeoN runtime hold raw references, ~argList calls MPI_Finalize.
    arg_list = pyf.argList(["failingRank", "-parallel"])
    time = pyf.Time(arg_list)
    runtime = nfb.create_adapter_run_time(time, sys.argv[1])
    pressure = nfb.read_scalar_volume_field(runtime, "p")
    if pyf.Pstream.myProcNo() == 1:
        raise RuntimeError("rank 1 fails on purpose")
    # Rank 1 never joins this reduction.
    pyf.gMax(pyf.scalarField(np.array([1.0])))
    del pressure, runtime, time, arg_list


if __name__ == "__main__":
    main()
