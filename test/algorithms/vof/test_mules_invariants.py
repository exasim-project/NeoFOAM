# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Physical invariants of the NeoFOAM MULES explicit solve: boundedness and mass conservation.

MULES bounds alpha only for a divergence-free flux, which zeroGradient walls give only for
the uniform translation; ``alpha`` because a fixedValue patch at an outflow removes alpha
the cell does not hold.
"""

from __future__ import annotations

import numpy as np
import pytest
from _templates.meshes import PARITY_MESHES

from ._outputs import unpack
from .conftest import EXECUTORS, Workers

# deltaT 0.02: Courant number below 0.3 on all meshes
_STEP = {"field": "alpha", "velocity": "UTranslation", "delta_t": 0.02, "n_corr": 1}


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", PARITY_MESHES)
def test_mules_explicit_solve_stays_bounded(workers: Workers, mesh: str, executor: str) -> None:
    _, neon = workers(mesh, executor)

    result = unpack(neon.evaluate("mules_explicit", **_STEP, n_steps=20), "alpha")

    # OpenFOAM itself undershoots by ~4e-8: nLimiterIter = 3 does not converge the limiter
    assert result.min() >= -1e-6, f"{mesh}/{executor}: min {result.min()}"
    assert result.max() <= 1.0 + 1e-6, f"{mesh}/{executor}: max {result.max()}"


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", PARITY_MESHES)
def test_mules_explicit_solve_conserves_mass(workers: Workers, mesh: str, executor: str) -> None:
    """One step: the wall cells hold alpha = 0, so no alpha crosses the walls."""
    openfoam, neon = workers(mesh, executor)
    volumes = openfoam.evaluate("volumes")
    # no step returns the field as read
    initial = unpack(neon.evaluate("mules_explicit", **_STEP, n_steps=0), "alpha")

    result = unpack(neon.evaluate("mules_explicit", **_STEP, n_steps=1), "alpha")

    # 1e-13 covers the round-off of summing up to 8000 cell masses
    np.testing.assert_allclose(
        np.sum(volumes * result),
        np.sum(volumes * initial),
        rtol=1e-13,
        atol=0.0,
        err_msg=f"{mesh}/{executor}",
    )
