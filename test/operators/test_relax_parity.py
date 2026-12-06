# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``nfb.relax(eqn.linear_system(), U, alpha)`` against OpenFOAM's ``fvMatrix::relax(alpha)``.

The operator case's ``div(phi,U) Gauss linear`` matrix is not diagonally dominant
(half of every face flux sits on each side), so the dominance clamp is active in
every cell and the relaxed diagonal is far from the round-off of the unrelaxed one
(see ``test_equation_relax.py``). alpha = 1 checks the clamp alone, alpha < 1 the
scaling on top of it. The diagonal per volume is compared (OpenFOAM's ``A()``,
NeoN's ``1/rAU``); the tolerance is round-off relative to its peak.
"""

from __future__ import annotations

import numpy as np
import pytest
from backends import nb, pyb
from case_setup import flux, simulation
from conftest import EXECUTORS, MESH_NAMES


@pytest.mark.parametrize("alpha", [1.0, 0.7])
@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESH_NAMES)
def test_relax_system_matches_openfoam(mesh: str, executor: str, alpha: float) -> None:
    sim = simulation(mesh, executor)
    x, y, z = sim.mesh.cell_centres.T

    U = sim.field("U")
    u = np.asarray(U)
    u[:, 0] = 1.0 + np.sin(np.pi * y) + 0.5 * np.sin(np.pi * x)
    u[:, 1] = 0.5 + np.cos(np.pi * x) + 0.5 * np.cos(np.pi * y)
    u[:, 2] = 0.1 + 0.2 * np.sin(np.pi * z)
    U[:] = u
    phi = flux(U)

    relaxed = nb.imp.div_relaxed_diagonal(phi, U, alpha)

    expected = pyb.fvm.div_relaxed_diagonal(phi, U, alpha)
    np.testing.assert_allclose(
        relaxed,
        expected,
        rtol=0.0,
        atol=1e-12 * np.abs(expected).max(),
        err_msg=f"{mesh} alpha {alpha}",
    )
