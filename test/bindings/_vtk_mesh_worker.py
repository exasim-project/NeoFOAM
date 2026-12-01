# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Export a case's mesh through ``vtk_cells``/``vtk_patches`` → ``<case>/<source>.npz``.

``python _vtk_mesh_worker.py <case> pybfoam|runtime``: the mesh is pybFoam's own
``fvMesh`` or the NeoN runtime's ``runtime.mesh``, one ``Foam::Time`` per process.
The ``pybfoam`` role also saves ``patch_values`` of ``0/T`` and ``0/U``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import neon._neon as nn
import numpy as np
import pybFoam as pyf

from neofoam import neofoam_bindings as nfb

os.environ.setdefault("FOAM_SIGFPE", "false")


def _arrays(mesh: Any) -> dict[str, np.ndarray]:
    """The cells, the polyhedra's faces and each patch's arrays, flat for ``np.savez``."""
    cells = nfb.vtk_cells(mesh)
    arrays = {key: cells[key] for key in ("points", "connectivity", "offsets", "cell_types")}
    arrays.update({f"faces_{key}": value for key, value in cells["faces"].items()})
    for patch in nfb.vtk_patches(mesh):
        for key in ("points", "connectivity", "offsets", "cell_types"):
            arrays[f"patch_{patch['name']}_{key}"] = patch[key]
        arrays[f"patch_{patch['name']}_index"] = np.array(patch["index"])
    return arrays


def export(case: Path, source: str) -> None:
    """Export the mesh of ``source`` into ``<case>/<source>.npz``."""
    arg_list = pyf.argList(["vtk_mesh", "-case", str(case)])
    time = pyf.Time(arg_list)
    if source == "runtime":
        nn.initialize(["neon"])
        runtime = nfb.create_adapter_run_time(time, "Serial")
        np.savez(case / f"{source}.npz", **_arrays(runtime.mesh))
        return
    mesh = pyf.fvMesh(time)
    arrays = _arrays(mesh)
    for name, kind in (("T", pyf.volScalarField), ("U", pyf.volVectorField)):
        for index, values in enumerate(nfb.patch_values(kind.read_field(mesh, name))):
            arrays[f"values_{name}_{index}"] = values
    np.savez(case / f"{source}.npz", **arrays)


def main() -> None:
    export(Path(sys.argv[1]), sys.argv[2])
    # Result is already on disk; NeoN/Kokkos + OpenFOAM teardown at interpreter exit
    # is fragile, so exit hard.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
