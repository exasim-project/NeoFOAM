# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Reads ``phi`` into NeoN and writes it back, per rank: ``-parallel``.

Saves ``round_trip_<rank>.npz``: the face values OpenFOAM reads before (``read``) and after
(``written``) the round trip, and the NeoN layout in between, both in OpenFOAM's face order
(internal faces, then every patch in patch order).
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path
from typing import Any

import neon._neon as nn
import numpy as np
import pybFoam as pyf
from pybFoam import surfaceScalarField

from neofoam import neofoam_bindings as nfb


def _faces(mesh: Any, field: Any) -> dict[str, np.ndarray]:
    """The internal values and each patch's, by patch name."""
    boundary = mesh.boundary()
    patches = [boundary[i] for i in range(len(boundary))]
    return {"internal": np.array(field.internalField())} | {
        str(patch.name()): np.array(field[str(patch.name())]) for patch in patches
    }


def _run(parallel: list[str]) -> None:
    """Read, convert, write and read again; all NeoN objects die with this frame."""
    arg_list = pyf.argList(["faceFluxRoundTripWorker", *parallel])
    run_time = pyf.Time(arg_list)
    rt = nfb.create_adapter_run_time(run_time, "Serial")
    mesh = rt.mesh
    read = _faces(mesh, surfaceScalarField.read_field(mesh, "phi", False))
    phi = nfb.create_phi(rt, "U")
    layout = {
        "neon_internal": np.asarray(phi.internal_vector().copy_to_host()),
        "neon_boundary": np.asarray(phi.boundary_data_value().copy_to_host()),
    }
    nfb.write_flux(phi, rt)
    written = _faces(mesh, surfaceScalarField.read_field(mesh, "phi", False))
    boundary = mesh.boundary()
    processor = [str(boundary[i].name()) for i in range(len(boundary)) if boundary[i].coupled()]
    np.savez(
        Path.cwd() / f"round_trip_{pyf.Pstream.myProcNo()}.npz",
        **{f"read/{name}": values for name, values in read.items()},
        **{f"written/{name}": values for name, values in written.items()},
        **layout,
        processor=np.array(processor),
    )


def _main() -> None:
    nn.initialize(["faceFluxRoundTripWorker"])
    _run(sys.argv[1:])
    gc.collect()
    nn.finalize()


if __name__ == "__main__":
    _main()
