# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Run ``incompressibleVoF`` on a moving-mesh case and dump the mesh state it ended on.

One ``Foam::Time`` per process, so the run happens here and the test reads what
it emits. What it dumps is what the mesh-motion step is supposed to have produced:
whether the mesh moved at all, where its cell centres ended up, and the buoyancy
head ``gh`` that must have been rebuilt on those centres.

Usage: ``python _dynamic_mesh_worker.py``, in the case; emits through ``_worker.emit``.
"""

from __future__ import annotations

import numpy as np
from _worker import emit

from neofoam.solver.incompressibleVoF import run

if __name__ == "__main__":
    ctx = run(["incompressibleVoF"])
    mesh = ctx.mesh
    emit(
        {
            "dynamic": mesh.dynamic(),
            "moving": mesh.moving(),
            "end_time": float(ctx.models["runtime"].value()),
            "cell_centres": np.asarray(mesh.C().internalField()).tolist(),
            "gh": np.asarray(ctx.fields["gh"].internalField()).tolist(),
        }
    )
