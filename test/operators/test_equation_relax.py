# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Equation relaxation without a relaxation factor (neon only).

OpenFOAM's ``fvMatrix::relax()`` does nothing when ``relaxationFactors``
names no factor for the field, while a factor of 1 still applies the
diagonal-dominance clamp. The operator case has no ``relaxationFactors``, and
its ``div(phi,U) Gauss linear`` matrix is not diagonally dominant (half of
every face flux sits on each side), so a clamp would change the diagonal and
with it ``rAU``. ``relax()`` must therefore leave the diagonal unchanged.

The diagonal per volume (``1/rAU``) is compared, not ``rAU``: in cells whose face fluxes
cancel the convective diagonal is round-off, its sign and size differ between
two assemblies, and ``rAU`` blows up there. A clamp moves the diagonal by the
order of the face flux, far above that round-off.
"""

from __future__ import annotations

import numpy as np
import pytest
from backends import nb
from case_setup import flux, simulation
from conftest import EXECUTORS, MESH_NAMES


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESH_NAMES)
def test_relax_without_a_factor_leaves_the_matrix_unrelaxed(mesh: str, executor: str) -> None:
    sim = simulation(mesh, executor)
    x, y, z = sim.mesh.cell_centres.T

    U = sim.field("U")
    u = np.asarray(U)
    u[:, 0] = 1.0 + np.sin(np.pi * y) + 0.5 * np.sin(np.pi * x)
    u[:, 1] = 0.5 + np.cos(np.pi * x) + 0.5 * np.cos(np.pi * y)
    u[:, 2] = 0.1 + 0.2 * np.sin(np.pi * z)
    U[:] = u
    phi = flux(U)

    unrelaxed = nb.imp.div_rau(phi, U, "unrelaxed")
    relaxed = nb.imp.div_rau(phi, U, "relaxed")

    diag_unrelaxed = 1.0 / unrelaxed
    np.testing.assert_allclose(
        1.0 / relaxed,
        diag_unrelaxed,
        rtol=0.0,
        atol=1e-12 * np.abs(diag_unrelaxed).max(),
        err_msg=mesh,
    )
