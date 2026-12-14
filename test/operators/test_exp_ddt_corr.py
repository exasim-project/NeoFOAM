# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Scheme resolution of the explicit ddt flux correction (neon only).

``nfb.exp.ddt_corr`` reads the ddt scheme the way the momentum equation's
``DdtOperator`` does. An fvSchemes without a ``ddtSchemes`` section leaves the
equation on its BDF1 default, so the correction must match the case's
``default Euler`` (BDF1) one; it used to exit the process instead. Both sides
run the same kernel on the same fields, so they agree to round-off: 1e-12 of the peak.
"""

from __future__ import annotations

import numpy as np
import pytest
from backends import nb
from case_setup import flux, simulation
from conftest import EXECUTORS, MESH_NAMES


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESH_NAMES)
def test_ddt_corr_without_ddt_schemes_uses_bdf1(mesh: str, executor: str) -> None:
    sim = simulation(mesh, executor)
    x, y, z = sim.mesh.cell_centres.T

    U = sim.field("U")
    u = np.asarray(U)
    u[:, 0] = 1.0 + np.sin(np.pi * y) + 0.5 * np.sin(np.pi * x)
    u[:, 1] = 0.5 + np.cos(np.pi * x) + 0.5 * np.cos(np.pi * y)
    u[:, 2] = 0.1 + 0.2 * np.sin(np.pi * z)
    U[:] = u
    phi = flux(U)
    # a velocity 10 % off phi: the limited correction is nonzero, so a fall-back to
    # steadyState (zero correction) would show
    U[:] = 1.1 * u

    from_case = nb.exp.ddt_corr(U, phi, "fvSchemes")
    without_ddt_schemes = nb.exp.ddt_corr(U, phi, "noDdtSchemes")

    peak = np.abs(from_case).max()
    assert peak > 0.0
    np.testing.assert_allclose(
        without_ddt_schemes, from_case, rtol=0, atol=1e-12 * peak, err_msg=mesh
    )
