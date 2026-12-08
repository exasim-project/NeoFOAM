# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Run ``incompressibleFluid`` on the moving duct and dump the state it ended on.

One ``Foam::Time`` per process, so the run happens here and the test reads what
it emits. What it dumps is what the mesh-motion chain is supposed to have produced:
which mesh class was selected, whether it moved, where its cells ended up, the
face flux it left behind (relative to the mesh motion) and the face velocity
``Uf`` that flux was corrected against.

Run through ``_helpers.run_worker``, in the case directory.
"""

from __future__ import annotations

from _worker import emit, internal

from neofoam.solver.incompressibleFluid import run

if __name__ == "__main__":
    ctx = run(["incompressibleFluid"])
    mesh = ctx.mesh
    emit(
        {
            "mesh_type": type(mesh).__name__,
            "dynamic": mesh.dynamic(),
            "moving": mesh.moving(),
            "end_time": float(mesh.time().value()),
            "dynamic_mesh_controls": ctx.models["dynamic_mesh_controls"].model_dump(),
            "cell_centres": internal(mesh.C()),
            "phi": internal(ctx.fields["phi"]),
            "Uf": internal(ctx.models["Uf"]),
        }
    )
