# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""bound() of T or courant_numbers() of alpha per rank: ``<executor> <role> [-parallel]``."""

from __future__ import annotations

import gc
import sys
from pathlib import Path
from typing import Any

import neon._neon as nn
import numpy as np
import pybFoam as pyf

from neofoam import neofoam_bindings as nfb

#: The floor bound() lifts T to.
LOWER = 1e-3

#: The time step the Courant numbers are taken over.
DELTA_T = 0.01


def _run(executor: str, role: str, parallel: list[str]) -> None:
    """Evaluate the role on T; all NeoN objects die with this frame, before finalize."""
    arg_list = pyf.argList(["boundCourantParallelWorker", *parallel])
    run_time = pyf.Time(arg_list)
    rt = nfb.create_adapter_run_time(run_time, executor)
    result: dict[str, Any] = {"C": np.asarray(rt.mesh.C().internalField())}
    if role == "bound":
        field = nfb.read_scalar_volume_field(rt, "T")
        nfb.bound(field, LOWER)
        result["T"] = np.asarray(field.internal_vector().copy_to_host())
    else:
        alpha = nfb.read_scalar_volume_field(rt, "alpha")
        phi = nfb.create_phi(rt, "U")
        result["courant"] = np.asarray(nfb.courant_numbers(alpha, phi, DELTA_T))
    np.savez(Path.cwd() / f"{role}_{pyf.Pstream.myProcNo()}.npz", **result)


def _main() -> None:
    nn.initialize(["boundCourantParallelWorker"])
    _run(sys.argv[1], sys.argv[2], sys.argv[3:])
    gc.collect()
    nn.finalize()


if __name__ == "__main__":
    _main()
